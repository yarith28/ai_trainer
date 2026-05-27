#!/usr/bin/env python3
import argparse
import json
import sys
import time

import mlx.core as mx
from mlx_lm.generate import stream_generate
from mlx_lm.sample_utils import make_sampler
from mlx_lm.utils import load


def emit(event_type, **payload):
    print(json.dumps({"type": event_type, **payload}, ensure_ascii=False), flush=True)


def parse_args():
    parser = argparse.ArgumentParser(description="Stream MLX generation events as JSONL")
    parser.add_argument("--model", required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--system-prompt", default="")
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--temp", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--top-k", type=int, default=0)
    parser.add_argument("--min-p", type=float, default=0.0)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--adapter-path", default="")
    parser.add_argument("--prefill-response", default="")
    parser.add_argument("--verbose", default="False")
    return parser.parse_args()


def build_prompt(tokenizer, args):
    prompt = args.prompt.replace("\\n", "\n").replace("\\t", "\t")
    if not tokenizer.has_chat_template:
        return tokenizer.encode(prompt)

    messages = []
    if args.system_prompt:
        messages.append({"role": "system", "content": args.system_prompt})
    messages.append({"role": "user", "content": prompt})

    has_prefill = bool(args.prefill_response)
    if has_prefill:
        messages.append({"role": "assistant", "content": args.prefill_response})

    rendered = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        continue_final_message=has_prefill,
        add_generation_prompt=not has_prefill,
    )
    return tokenizer.encode(rendered, add_special_tokens=False)


def main():
    args = parse_args()
    if args.seed is not None:
        mx.random.seed(args.seed)

    started = time.perf_counter()
    status = "Loading model and adapter" if args.adapter_path else "Loading model"
    emit("status", status=status, progress=18)
    model, tokenizer = load(args.model, adapter_path=args.adapter_path or None)
    load_elapsed = time.perf_counter() - started

    emit("status", status="Tokenizing prompt", progress=35)
    prompt_tokens = build_prompt(tokenizer, args)
    sampler = make_sampler(
        args.temp,
        args.top_p,
        args.min_p,
        top_k=args.top_k,
        xtc_special_tokens=tokenizer.encode("\n") + list(tokenizer.eos_token_ids),
    )

    output_parts = []
    latest_stats = {
        "prompt_tokens": len(prompt_tokens),
        "prompt_tps": 0,
        "generation_tokens": 0,
        "generation_tps": 0,
        "peak_memory_gb": 0,
        "finish_reason": "",
        "adapter_path": args.adapter_path,
        "load_seconds": load_elapsed,
        "total_seconds": 0,
    }

    emit(
        "stats",
        stats=latest_stats,
        status=f"Prompt ready: {len(prompt_tokens)} tokens",
        progress=48,
    )
    emit("status", status="Generating", progress=55)

    for response in stream_generate(
        model,
        tokenizer,
        prompt_tokens,
        max_tokens=args.max_tokens,
        sampler=sampler,
    ):
        if response.text:
            output_parts.append(response.text)
            emit("token", text=response.text)

        latest_stats = {
            "prompt_tokens": response.prompt_tokens,
            "prompt_tps": response.prompt_tps,
            "generation_tokens": response.generation_tokens,
            "generation_tps": response.generation_tps,
            "peak_memory_gb": response.peak_memory,
            "finish_reason": response.finish_reason or "",
            "adapter_path": args.adapter_path,
            "load_seconds": load_elapsed,
            "total_seconds": time.perf_counter() - started,
        }

        if (
            response.generation_tokens == 1
            or response.generation_tokens % 8 == 0
            or response.finish_reason
        ):
            progress = min(
                94,
                55 + int((response.generation_tokens / max(1, args.max_tokens)) * 39),
            )
            emit(
                "stats",
                stats=latest_stats,
                status=f"Generated {response.generation_tokens} tokens",
                progress=progress,
            )

    latest_stats["total_seconds"] = time.perf_counter() - started
    emit(
        "done",
        output="".join(output_parts),
        stats=latest_stats,
        status="Complete",
        progress=100,
    )


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        emit("error", error=str(exc), status="Error", progress=100)
        sys.exit(1)
