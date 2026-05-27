#!/usr/bin/env python3
import argparse
import json
import random
import re
import sys
import time
from pathlib import Path

import mlx.core as mx
from mlx_lm.generate import stream_generate
from mlx_lm.sample_utils import make_sampler
from mlx_lm.utils import load


SUPPORTED_SUFFIXES = {".md", ".txt", ".text"}


def emit(event_type, **payload):
    print(json.dumps({"type": event_type, **payload}, ensure_ascii=False), flush=True)


def parse_args():
    parser = argparse.ArgumentParser(description="Generate LoRA JSONL data from docs")
    parser.add_argument("--model", required=True)
    parser.add_argument("--docs-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--examples-per-chunk", type=int, default=4)
    parser.add_argument("--max-chunks", type=int, default=20)
    parser.add_argument("--chunk-chars", type=int, default=2500)
    parser.add_argument("--valid-ratio", type=float, default=0.15)
    parser.add_argument("--test-ratio", type=float, default=0.10)
    parser.add_argument("--max-tokens", type=int, default=1800)
    parser.add_argument("--temp", type=float, default=0.0)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def read_docs(docs_dir):
    docs = []
    for path in sorted(Path(docs_dir).rglob("*")):
        if not path.is_file() or path.suffix.lower() not in SUPPORTED_SUFFIXES:
            continue
        if path.name.lower() == "readme.md":
            continue
        text = path.read_text(encoding="utf-8", errors="ignore").strip()
        if text:
            docs.append((path, text))
    return docs


def chunk_text(text, chunk_chars):
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    chunks = []
    current = []
    current_len = 0

    for paragraph in paragraphs:
        if current and current_len + len(paragraph) + 2 > chunk_chars:
            chunks.append("\n\n".join(current))
            current = []
            current_len = 0
        if len(paragraph) > chunk_chars:
            for start in range(0, len(paragraph), chunk_chars):
                part = paragraph[start : start + chunk_chars].strip()
                if part:
                    chunks.append(part)
            continue
        current.append(paragraph)
        current_len += len(paragraph) + 2

    if current:
        chunks.append("\n\n".join(current))
    return chunks


def build_generation_prompt(source_ref, chunk, examples_per_chunk):
    return f"""Create {examples_per_chunk} supervised fine-tuning examples for a local domain QA assistant.

Use only this source chunk. Do not invent facts.

Source: {source_ref}

Chunk:
{chunk}

Each example must train this behavior:
- The user message includes Context and Question.
- The assistant message is a JSON string only.
- If the question is answerable from the context, use unknown=false and include the source.
- If the question is not answerable from the context, use unknown=true, answer="", confidence="low", sources=[].
- Include at least one unknown example if possible.

Return only a JSON array. No markdown. No commentary.

Required item shape:
[
  {{
    "messages": [
      {{"role": "user", "content": "Context:\\n[source:{source_ref}]\\n...\\n\\nQuestion:\\n..."}},
      {{"role": "assistant", "content": "{{\\"answer\\":\\"...\\",\\"confidence\\":\\"high\\",\\"sources\\":[\\"{source_ref}\\"],\\"unknown\\":false}}"}}
    ]
  }}
]"""


def strip_json_fence(text):
    text = text.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if len(lines) >= 3 and lines[-1].strip() == "```":
            text = "\n".join(lines[1:-1]).strip()
            if text.startswith("json\n"):
                text = text[5:].strip()
    return text


def parse_examples(text):
    text = strip_json_fence(text)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start = text.find("[")
        end = text.rfind("]")
        if start >= 0 and end > start:
            return json.loads(text[start : end + 1])
        raise


def normalize_assistant_content(content, source_ref):
    if isinstance(content, str):
        try:
            parsed = json.loads(strip_json_fence(content))
        except json.JSONDecodeError:
            parsed = {"answer": content.strip(), "confidence": "medium", "sources": [source_ref], "unknown": False}
    elif isinstance(content, dict):
        parsed = content
    else:
        parsed = {"answer": "", "confidence": "low", "sources": [], "unknown": True}

    unknown = bool(parsed.get("unknown", False))
    answer = "" if unknown else str(parsed.get("answer", "")).strip()
    confidence = str(parsed.get("confidence", "low" if unknown else "medium")).lower()
    if confidence not in {"high", "medium", "low"}:
        confidence = "low" if unknown else "medium"
    sources = parsed.get("sources", [])
    if not isinstance(sources, list):
        sources = [str(sources)]
    sources = [] if unknown else [str(s) for s in sources if str(s).strip()] or [source_ref]

    return json.dumps(
        {
            "answer": answer,
            "confidence": confidence,
            "sources": sources,
            "unknown": unknown,
        },
        ensure_ascii=False,
        separators=(",", ":"),
    )


def normalize_example(item, source_ref, chunk):
    if not isinstance(item, dict):
        return None
    messages = item.get("messages")
    if not isinstance(messages, list) or len(messages) < 2:
        return None

    user_message = next((m for m in messages if m.get("role") == "user"), messages[0])
    assistant_message = next((m for m in messages[::-1] if m.get("role") == "assistant"), messages[-1])
    user_content = str(user_message.get("content", "")).strip()
    if "Context:" not in user_content or "Question:" not in user_content:
        user_content = f"Context:\n[source:{source_ref}]\n{chunk}\n\nQuestion:\n{user_content}"

    assistant_content = normalize_assistant_content(assistant_message.get("content", ""), source_ref)
    return {
        "messages": [
            {"role": "user", "content": user_content},
            {"role": "assistant", "content": assistant_content},
        ]
    }


def render_prompt(tokenizer, prompt):
    messages = [
        {
            "role": "system",
            "content": "You create high-quality supervised fine-tuning data. Return only valid JSON.",
        },
        {"role": "user", "content": prompt},
    ]
    if tokenizer.has_chat_template:
        rendered = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        return tokenizer.encode(rendered, add_special_tokens=False)
    return tokenizer.encode(prompt)


def generate_text(model, tokenizer, prompt, max_tokens, temp):
    sampler = make_sampler(
        temp,
        1.0,
        0.0,
        top_k=0,
        xtc_special_tokens=tokenizer.encode("\n") + list(tokenizer.eos_token_ids),
    )
    tokens = render_prompt(tokenizer, prompt)
    parts = []
    latest = {
        "prompt_tokens": len(tokens),
        "generation_tokens": 0,
        "generation_tps": 0,
        "peak_memory_gb": 0,
    }
    for response in stream_generate(
        model,
        tokenizer,
        tokens,
        max_tokens=max_tokens,
        sampler=sampler,
    ):
        if response.text:
            parts.append(response.text)
        latest = {
            "prompt_tokens": response.prompt_tokens,
            "generation_tokens": response.generation_tokens,
            "generation_tps": response.generation_tps,
            "peak_memory_gb": response.peak_memory,
        }
    return "".join(parts), latest


def split_examples(examples, valid_ratio, test_ratio, seed):
    rng = random.Random(seed)
    shuffled = list(examples)
    rng.shuffle(shuffled)
    total = len(shuffled)
    test_count = int(total * test_ratio)
    valid_count = int(total * valid_ratio)
    if total >= 3:
        if test_ratio > 0:
            test_count = max(1, test_count)
        if valid_ratio > 0:
            valid_count = max(1, valid_count)
    train_count = max(0, total - valid_count - test_count)
    return (
        shuffled[:train_count],
        shuffled[train_count : train_count + valid_count],
        shuffled[train_count + valid_count :],
    )


def write_jsonl(path, rows):
    with path.open("w", encoding="utf-8") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")


def main():
    args = parse_args()
    started = time.perf_counter()
    docs_dir = Path(args.docs_dir)
    output_dir = Path(args.output_dir)
    output_files = [output_dir / "train.jsonl", output_dir / "valid.jsonl", output_dir / "test.jsonl"]

    if not docs_dir.is_dir():
        raise FileNotFoundError(f"Docs directory not found: {docs_dir}")
    if not args.overwrite:
        existing = [str(path) for path in output_files if path.exists()]
        if existing:
            raise FileExistsError(f"Output files already exist: {', '.join(existing)}")

    docs = read_docs(docs_dir)
    if not docs:
        raise ValueError(f"No .md or .txt documents found in {docs_dir}")

    emit("status", status=f"Found {len(docs)} source docs", progress=8)
    chunks = []
    for path, text in docs:
        rel = path.relative_to(docs_dir)
        for index, chunk in enumerate(chunk_text(text, args.chunk_chars), start=1):
            chunks.append((f"{rel}#chunk-{index}", chunk))

    chunks = chunks[: max(1, args.max_chunks)]
    emit("status", status=f"Prepared {len(chunks)} chunks", progress=15)

    emit("status", status="Loading model", progress=20)
    model, tokenizer = load(args.model)

    examples = []
    failed = 0
    latest_generation = {}

    for index, (source_ref, chunk) in enumerate(chunks, start=1):
        progress = 25 + int((index - 1) / max(1, len(chunks)) * 60)
        emit(
            "status",
            status=f"Generating examples for {source_ref}",
            progress=progress,
        )
        prompt = build_generation_prompt(source_ref, chunk, args.examples_per_chunk)
        text, generation_stats = generate_text(model, tokenizer, prompt, args.max_tokens, args.temp)
        latest_generation = generation_stats

        try:
            generated = parse_examples(text)
            if not isinstance(generated, list):
                generated = []
        except Exception as exc:
            failed += 1
            emit("log", message=f"Could not parse examples for {source_ref}: {exc}")
            continue

        added = 0
        for item in generated:
            normalized = normalize_example(item, source_ref, chunk)
            if normalized:
                examples.append(normalized)
                added += 1
                emit("example", example=normalized)

        emit(
            "stats",
            status=f"Added {added} examples from {source_ref}",
            progress=min(88, progress + 5),
            stats={
                "docs": len(docs),
                "chunks": len(chunks),
                "processed_chunks": index,
                "examples": len(examples),
                "failed_chunks": failed,
                "total_seconds": time.perf_counter() - started,
                **latest_generation,
            },
        )

    if not examples:
        raise ValueError("No training examples were generated.")

    output_dir.mkdir(parents=True, exist_ok=True)
    train, valid, test = split_examples(examples, args.valid_ratio, args.test_ratio, args.seed)
    write_jsonl(output_dir / "train.jsonl", train)
    write_jsonl(output_dir / "valid.jsonl", valid)
    write_jsonl(output_dir / "test.jsonl", test)

    preview = "\n".join(json.dumps(row, ensure_ascii=False) for row in examples[:5])
    emit(
        "done",
        status="Complete",
        progress=100,
        preview=preview,
        files={
            "train": str(output_dir / "train.jsonl"),
            "valid": str(output_dir / "valid.jsonl"),
            "test": str(output_dir / "test.jsonl"),
        },
        stats={
            "docs": len(docs),
            "chunks": len(chunks),
            "processed_chunks": len(chunks),
            "examples": len(examples),
            "train_examples": len(train),
            "valid_examples": len(valid),
            "test_examples": len(test),
            "failed_chunks": failed,
            "total_seconds": time.perf_counter() - started,
            **latest_generation,
        },
    )


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        emit("error", error=str(exc), status="Error", progress=100)
        sys.exit(1)
