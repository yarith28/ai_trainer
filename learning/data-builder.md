# Data Builder

The app has a Data Builder tab for creating training data from docs.

Flow:

```text
domain_docs/
-> Data Builder
-> data/finetune/train.jsonl
-> data/finetune/valid.jsonl
-> data/finetune/test.jsonl
-> Model Training tab
-> adapters/domain-lora/
```

The Data Builder should be used to draft examples, not blindly approve them.

Review examples before long training runs.

## What It Generates

The Data Builder reads `.md` and `.txt` files from `domain_docs/`.

It asks the local model to create supervised examples in JSONL format.

Each row is meant to teach behavior like:

- answer with strict JSON
- include sources when the context supports the answer
- return `unknown: true` when the context does not support the answer
- avoid markdown and extra explanation

## Output Files

The generated files are:

```text
data/finetune/train.jsonl
data/finetune/valid.jsonl
data/finetune/test.jsonl
```

The Model Training tab uses these files.

## Review Rule

Generated training data is a draft.

Bad examples will teach the adapter bad habits.

Before a long training run, review the preview rows and inspect the JSONL files.
