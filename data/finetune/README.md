# Fine-Tuning Data

Place MLX LoRA data here:

- `train.jsonl`
- `valid.jsonl`
- `test.jsonl` optional

Supported JSONL rows include chat format:

```json
{"messages":[{"role":"user","content":"Question"},{"role":"assistant","content":"Answer"}]}
```

or prompt/completion format:

```json
{"prompt":"Question","completion":"Answer"}
```
