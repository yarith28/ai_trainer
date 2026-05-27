# Tokenizer and Tokens

## Tokenizer

A tokenizer converts text into tokens that the model can understand.

The model does not read text directly like a human. It reads numbers.

Flow:

```text
text
-> tokenizer
-> token IDs
-> model
-> output token IDs
-> tokenizer
-> text
```

Example:

```text
"strict JSON"
```

might become tokens like:

```text
"strict", " JSON"
```

or smaller pieces depending on the tokenizer.

## Why Tokenizers Matter

Tokenizers affect:

- context length
- speed
- memory use
- training data format
- how the model sees words
- how JSON and special characters are represented

## Token IDs

Each token has a number ID.

The model predicts the next token ID, not the next word.

Example idea:

```text
"hello" -> 14990
","     -> 11
```

The exact IDs depend on the tokenizer.

## Chat Template

Instruction models use a chat template to format messages.

Our Qwen model expects messages to be wrapped with special tokens like:

```text
system message
user message
assistant message
```

The tokenizer applies that template before the model sees the prompt.

This is why our scripts use the model's tokenizer instead of manually joining text whenever possible.

## Prompt Tokens

Prompt tokens are the tokens used by the input:

- system prompt
- domain context
- user question
- any JSON instructions

Large prompts use more memory and reduce speed.

## Generated Tokens

Generated tokens are the tokens produced by the model.

More generated tokens means:

- longer answers
- slower response
- more memory and compute use

## Project Rule

Use the tokenizer that comes with the model.

Do not mix tokenizers from different models.

For this project:

```text
models/Qwen3-4B-Instruct-2507-4bit-mlx-4bit/tokenizer.json
```

belongs with:

```text
models/Qwen3-4B-Instruct-2507-4bit-mlx-4bit/model.safetensors
```

They should stay together.
