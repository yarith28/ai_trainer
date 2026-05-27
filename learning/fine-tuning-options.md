# Fine-Tuning Options

## Mask Prompt

Mask prompt is a fine-tuning option.

It means the model is trained only on the assistant's answer, not on the user's prompt.

Example training row:

```json
{"messages":[{"role":"user","content":"What should you return if the answer is not in context?"},{"role":"assistant","content":"{\"answer\":\"\",\"confidence\":\"low\",\"sources\":[],\"unknown\":true}"}]}
```

With mask prompt on:

```text
user prompt      = used as input, but not scored as something to learn to copy
assistant answer = scored and learned
```

This is usually what we want.

## Why Use Mask Prompt

Mask prompt helps the model learn:

- how to answer
- the JSON format
- the correct field names
- when to return `unknown`

without teaching it to reproduce the user's question.

## Mask Prompt Default

For this project, use:

```text
mask_prompt = on
```

Turn it off only for simple raw text continuation training, which is not our main goal.

## Gradient Checkpointing

Gradient checkpointing is a memory-saving option for fine-tuning.

Fine-tuning needs to remember many intermediate calculations. Gradient checkpointing stores fewer of them and recomputes some during training.

Tradeoff:

```text
less memory use
slower training
```

## Why Use Gradient Checkpointing

Use gradient checkpointing when:

- training uses too much memory
- the sequence length is large
- batch size is more than 1
- the model is large for the machine

## Gradient Checkpointing Default

For a Mac Mini M4, use:

```text
gradient_checkpointing = on
```

This is safer for local LoRA training.

If training is stable and you want more speed, you can try turning it off.

## Simple Fine-Tuning Defaults

For our first LoRA training runs:

```text
mask_prompt = on
gradient_checkpointing = on
batch_size = 1
learning_rate = 0.00001
fine_tune_type = lora
```

This setup is conservative and easier to debug.
