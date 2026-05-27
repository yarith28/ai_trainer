# AI Trainer

Local AI trainer console for an MLX Qwen model on Apple Silicon.

## Run the Electron UI

```bash
./ui.sh
```

Or:

```bash
npm run ui
```

The UI has three tabs:

- Prompt Lab: prompt, context, JSON mode, model settings, progress, logs, raw output, parsed JSON, and runtime performance stats.
- Data Builder: reads `.md`/`.txt` files from `domain_docs/`, asks the local model to draft JSONL examples, and writes `train.jsonl`, `valid.jsonl`, and `test.jsonl`.
- Model Training: LoRA/DoRA/full training controls, adapter output path, progress, logs, training loss, validation loss, throughput, and memory stats.

Directory fields include Browse buttons that open the native folder picker. The app auto-creates docs, data, adapter, and output folders when they do not exist. Model folders still need to exist because they must contain model files.

Form fields include `?` help buttons with quick setting explanations.

For development with hot reload:

```bash
./ui.sh --dev
```

Renderer file changes reload the window. Main/preload changes relaunch Electron.

## Run One Prompt

```bash
./ask.sh "Say hello in one short sentence."
```

## Run Terminal Chat

```bash
./chat.sh
```

## Domain Docs

Put source documents in `domain_docs/`. The next layer is an ingest/search script that retrieves context automatically before calling the model.

## Learning Notes

Project AI terminology notes live in `learning/`.

Start with:

```text
learning/README.md
```

## Fine-Tuning Data

Put MLX LoRA training files in `data/finetune/`:

```text
train.jsonl
valid.jsonl
test.jsonl
```

You can create those files from the UI's Data Builder tab.
