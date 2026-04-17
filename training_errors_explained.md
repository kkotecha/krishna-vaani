# KrishnaVaani Training — Errors & Fixes

A plain-language guide to every error we hit while finetuning Gemma 4 on Kaggle T4 GPU.

## 1. Pickle Error (ConfigModuleInstance)

**What happened:** The training tool tried to split work across multiple CPU cores to go faster. To do that, it needed to make copies of the Gemma 4 "processor" (the translator that converts text to numbers). But this translator was too complex to copy.

**Fix:** Told it to use just 1 core (`dataset_num_proc=1`).

## 2. SFTConfig / SFTTrainer Keyword Errors

**What happened:** The training library (TRL) updated its code and renamed some settings. Like if a restaurant renamed "starter" to "appetizer" on their menu — same dish, different name.

**Fix:** Used the new names (`processing_class` instead of `tokenizer`, removed `max_seq_length` from SFTConfig).

## 3. "int object has no attribute mean"

**What happened:** We loaded the model using `FastLanguageModel` (meant for a different type of training called RL). It's like putting diesel in a petrol car — the engine runs but produces garbage. The model was returning `0` instead of an actual loss score.

**Fix:** Switched to `FastModel` — the correct loader for Gemma 4 text finetuning, as per official Unsloth docs.

## 4. Out of Memory (OOM)

**What happened:** The T4 GPU has ~15 GB of memory. Gemma 4 E4B includes a built-in "eye" (vision system) that loads even when you only need text. It ate up 14.35 GB, leaving nothing for training.

**Fix:** Switched to **Gemma 4 E2B** (smaller model, ~8 GB), leaving 7.5 GB for training.

## 5. Old Model Stuck in Memory

**What happened:** Even after errors, the old model stayed in GPU memory — like a program you forgot to close. The new model couldn't fit alongside it.

**Fix:** Full kernel restart (`Run > Restart & clear cell outputs`) to clear everything.

## 6. Import Order Warning

**What happened:** Unsloth needs to be imported first so it can apply speed optimizations to all other libraries. Like a coach who needs to brief the team before the game starts, not after.

**Fix:** Moved `from unsloth import FastModel` to the very first import line, before `trl` and `transformers`.

## Key Takeaway

Most issues came from Gemma 4 being brand new (April 2026) and the tools not yet having perfect documentation for it. The [official Unsloth Gemma 4 docs](https://unsloth.ai/docs/models/gemma-4/train) saved us — always check the official source first.

## What Actually Worked

- **Model:** `unsloth/gemma-4-E2B-it` (not E4B — too large for T4)
- **Loader:** `FastModel` (not `FastLanguageModel`)
- **LoRA:** `FastModel.get_peft_model()` with `finetune_language_layers=True`
- **Chat template:** `get_chat_template(tokenizer, chat_template="gemma-4-thinking")`
- **Trainer:** `SFTTrainer` with `dataset_num_proc=1` and `train_on_responses_only()`
- **GPU:** Kaggle T4 with full kernel restart before loading
