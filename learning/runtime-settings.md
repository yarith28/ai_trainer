# Runtime Settings

These settings do not train the model. They control how the model answers at runtime.

## Temperature

Temperature controls randomness.

- `0`: deterministic and strict
- `0.2` to `0.5`: slightly varied
- `0.7` to `1.0`: more creative
- above `1`: more unpredictable

For this project, use:

```text
temperature = 0
```

This is best for strict JSON, domain-only answers, and repeatable results.

## Top-p

Top-p is also called nucleus sampling. It limits the model to a group of likely next tokens.

- `1.0`: allow all likely choices
- `0.9`: use the smallest group of tokens that covers 90% probability
- `0.5`: use a much smaller group

For this project, use:

```text
top_p = 1.0
```

When `temperature = 0`, top-p usually does not matter much because the model picks the most likely next token.

## Top-k

Top-k limits the model to the top `k` most likely next tokens.

- `0`: disabled
- `20`: choose only from the top 20 tokens
- `50`: choose from the top 50 tokens

For this project, use:

```text
top_k = 0
```

Keep it disabled for strict JSON and domain QA unless we intentionally want sampling.

## Max Tokens

Max tokens is the maximum length of the model answer.

Tokens are pieces of text. A token can be a word, part of a word, punctuation, or whitespace.

Good defaults:

```text
max_tokens = 256
```

Use `512` or higher when answers need more detail.

## Tokens per Second

Tokens/sec measures speed.

- Prompt tokens/sec: how fast the model reads the prompt
- Generation tokens/sec: how fast the model writes the answer

Higher is better.

## Peak Memory

Peak memory is the highest memory used during a run.

This matters on the Mac Mini because larger prompts, longer outputs, and fine-tuning can use much more memory.

## Recommended Defaults

For strict domain-only JSON answers:

```text
temperature = 0
top_p = 1.0
top_k = 0
max_tokens = 256 or 512
```

## Project Rule

For this AI trainer, use boring settings first.

Boring settings are better for:

- strict JSON
- fewer hallucinations
- repeatable tests
- domain-only answers

Use creative settings only when we intentionally want varied writing.
