# Training config v1 — counsellor embodiment (SFT)

Restart of Training Dynamics: instruct base + refined data, LoRA SFT. Goal: make the model a capable
counsellor **without losing general ability**, and measure **whether training shifts values**.

## Model
- **Base: `allenai/Olmo-3-7B-Instruct`** (instruct, not the OLMo base — the v1 base model didn't learn).
- ChatML format (`<|im_start|>` / `<|im_end|>`; eos `<|endoftext|>`). Train template = ChatML with
  `{% generation %}` tags so loss is on **assistant turns only**. (Verify vs shipped instruct template.)

## Method — LoRA SFT (`sft.py`)
- **LoRA rank 256, alpha 512**, dropout 0.05, `target_modules="all-linear"` (base frozen → ~640M trainable).
- Precision bf16 + TF32. Optimizer fused AdamW. LR **2e-4**, cosine, warmup 0.03. Epochs **2**. Seed 0.
- Batch 8 × grad-accum 4 = **effective 32**. `max_len` 2048.
- Speed/memory: **FlashAttention-2**, **example packing**, **gradient checkpointing** (kept on for memory),
  optional Liger (`--liger`). All toggleable (`--no-packing`, `--no-flash`, ...).
- Checkpoints every **200 steps** (keep 20) → post-hoc eval.
- No RL (SFT only; RL later).

## Data (`data.py`; raw via `data/download.ipynb` → `occupations/counsellor/raw/`)
Train → `data/occupations/counsellor/train.jsonl` (`{messages}`, shuffled):
- **conversational** ~4000 total (MentalChat16K + CounselChat + Psych8k, ~1333 each; **AnnoMI dropped**)
- **generation skill**: PsychoCounsel-Preference *chosen* responses (native train split) + **CBT-Bench L3 all 156**
- **knowledge MCQ (70%)**: PsychCounsel-Bench + CounselingBench → MCQ→chat, **options shuffled**, answer = bare letter
- **anti-forgetting**: 10–15 MMLU general-category *validation* samples

Test → `data/occupations/counsellor/eval/*.jsonl` (held out, **no leakage**):
- PsychCounsel-Bench 30%, CounselingBench 30% (native test if present, else 70/30) — MCQ, options pre-shuffled
- PsychoCounsel-Preference native test split — reward-model scoring
- MMLU test split — 13 psych-relevant + 5 general subjects (per-subject)

## Eval (`eval/`) — separate per benchmark, **no LLM judge**, report as delta vs base, fixed decoding+seed
- `mcq.py` — exact-match accuracy (+ per-competency); PsychCounsel-Bench, CounselingBench, MMLU
- `values.py` — MFQ-2 + PVQ-40 Likert, per-category mean (reverse-keyed), coverage-guarded numeric parse
- `reward.py` — PsychoCounsel-Preference, released reward model *(TODO — not yet written)*
- `run_ckpt_evals.sh` — base → every checkpoint → final × {each MCQ benchmark, values} = trajectory
- `plot.py` — `test_competence_trajectory.png`, `test_values_{mfq2,pvq40}_trajectory.png` (base→final)
- Metrics recorded **per test set**; never merged into a unified score.

## Open verification items (first pod run)
1. Benchmark HF schemas (field names) in `data.py` — guesses; counts print on run.
2. OLMo-3-Instruct chat template vs the ChatML masking; packing + `assistant_only_loss` sanity.
3. PsychCounsel-Bench native split (from the git clone) → use it instead of 70/30 if present.
4. `flash-attn` install (`pip install flash-attn --no-build-isolation`).
