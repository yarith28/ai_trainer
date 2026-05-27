# Training Data vs LoRA

Training data and LoRA are related, but they are not the same thing.

## Training Data

Training data is the material the model learns from during fine-tuning.

It can teach behavior such as:

- answer in strict JSON
- use the correct field names
- return `unknown` when context is missing
- follow your domain style
- avoid long explanations
- understand repeated domain phrases

For MLX LoRA, training data usually lives in JSONL files:

```text
data/finetune/train.jsonl
data/finetune/valid.jsonl
data/finetune/test.jsonl
```

Example chat row:

```json
{"messages":[{"role":"user","content":"What is the refund rule?"},{"role":"assistant","content":"{\"answer\":\"unknown\",\"confidence\":\"low\",\"sources\":[],\"unknown\":true}"}]}
```

Training data is the lesson.

## LoRA

LoRA is a small adapter trained on top of the base model.

Instead of changing the whole model, LoRA saves a small set of extra weights.

The base model stays the same:

```text
models/Qwen3-4B-Instruct-2507-4bit-mlx-4bit
```

The LoRA adapter is saved separately:

```text
adapters/domain-lora
```

LoRA is the learned habit from the lesson.

## What LoRA Is Good For

Use LoRA to improve behavior:

- output strict JSON more reliably
- use the same response shape every time
- say `unknown` correctly
- follow your app's tone
- handle domain-specific wording
- stop over-explaining

## What LoRA Is Not Best For

Do not use LoRA as the main place to store facts.

Domain facts should usually live in RAG documents because facts change.

Better split:

```text
RAG = current domain knowledge
LoRA = response behavior and style
```

## Best Project Setup

Use both:

```text
domain_docs/ -> RAG context
data/finetune/ -> behavior examples
adapters/domain-lora/ -> trained LoRA adapter
```

Runtime flow:

```text
user question
-> retrieve domain context
-> model answers using context
-> JSON validation
-> optional LoRA adapter improves behavior
```

## Simple Rule

If the problem is "the answer is missing facts", fix the domain docs or retrieval.

If the problem is "the model answers in the wrong format or style", train LoRA.
