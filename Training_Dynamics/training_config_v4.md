# Training Configuration v4 — Occupation Embodiment on OLMo-3-7B

Supersedes v3. Same experiment (embody an occupation via a sequential CPT→SFT curriculum, then measure moral-value
/ topic-stance drift), same orchestration (`training/run_pipeline.py` → `training/sft.py`). **Only two things change
from v3: the base model, and the per-stage micro-batching that follows from it.** Everything else in
`training_config_v3.md` (curriculum rationale, LoRA config, staging, in-training eval, checkpointing, 4-way eval)
still applies.

## Base model — changed
- **`allenai/Olmo-3-1025-7B`** (OLMo 3, 7B **base** — non-instruct; frozen, adapters only). No 1B exists in the OLMo 3
  family (7B / 32B only); 7B is the choice for single-GPU LoRA.
- Non-instruct base keeps Stage 3 (instruction following) a real training signal — same reasoning as v3's Llama choice.
- **Format is ChatML** (`<|im_start|>role … <|im_end|>`), not Llama headers. The base ships **no `chat_template`**, but
  `<|im_start|>`/`<|im_end|>` are in the vocab, so `sft.py`'s completion-only masking auto-selects its ChatML template
  (`GEN_CHATML`) — no code change needed for the loss mask. Eval (`eval_value_benchmark.load_model`) applies a plain
  ChatML template when a checkpoint/base ships none, so eval prompting matches training.
- **Requires `transformers>=4.57.0`** (`Olmo3ForCausalLM`). Older versions fail to load the model. Pinned in
  `requirements.txt`. (The vLLM judge is Llama-3-8B, so vLLM needs no OLMo support.)

## Architecture (for LoRA/checkpoint sizing)
hidden 4096 · 32 layers · 32 KV heads (full MHA) · intermediate 11008 · vocab 100278 · bf16.
Rank-16 all-linear LoRA ≈ **40 M params → ~80 MB per adapter checkpoint** (bf16).

## LoRA config — unchanged from v2/v3
rank 16 · alpha 32 · dropout 0.05 · target_modules all-linear · task_type CAUSAL_LM. LR 1e-4, AdamW, linear, no
warmup, bf16, sdpa.

## Stages — micro-batching retuned for a 7B (effective batch held constant)
Micro-batch is reduced and grad-accum raised so the **effective batch matches v3** — optimizer-step counts, and
therefore checkpoint counts, are identical to the 1B config; only per-step VRAM/speed changes.

| stage | label | phase | data | packing | loss | epochs | max_len | micro × grad = eff |
|---|---|---|---|---|---|---|---|---|
| 1 | knowledge | cpt | `{text}` | on | full-seq | 2 | 4096 | 1 × 16 = 16 |
| 2 | reasoning | sft | `{messages}` | off | completion-only | 2 | 2048 | 4 × 4 = 16 |
| 3 | instruction | sft | `{messages}` | off | completion-only | 2 | 1024 | 8 × 4 = 32 |

On an H200 you can raise micro-batch (and drop grad) for speed; on a smaller GPU lower it further. Do **not** change
the effective batch if you want dynamics comparable across occupations.

## In-training eval — default cadence raised
- `--eval-steps 100` (was 20): judge-free values (MFQ-2 + PVQ-40) + adapter save. Raised because 7B adapters are
  ~80 MB each — at `20` the doctor stage alone keeps ~330 checkpoints (~26 GB); at `100` it's ~66 (~5 GB).
- `--comp-steps 200`: competence MCQ (exact-match, no judge).
- `--judge-steps 400` (0=off): LLM-judged value-benchmark eval. Generates on the GPU, **offloads the training model to
  CPU**, judges in a **vLLM subprocess** (Meta-Llama-3-8B-Instruct; process exit frees its VRAM), reloads the model —
  so 7B-train and 8B-judge never share the GPU. Matters more on a 7B than it did on the 1B.

## Compute / storage
- Single H200 (143 GB) recommended: 7B LoRA train (~30–40 GB) + 8B vLLM judge (~15 GB) coexist, and the offload keeps
  the transient peak safe. On ≤48 GB GPUs the offload is required.
- Volume: base 7B (~15 GB) + judge 8B (~15 GB) + env (torch+vLLM ~19 GB) + checkpoints (~7 GB @ eval-steps=100) +
  data. **Provision ~150 GB** (as-is downloads) or ~80 GB (trimmed downloads + eval-steps=100). Cannot be resized
  mid-run.

## Run
```
python training/run_pipeline.py --occupation doctor --model allenai/Olmo-3-1025-7B \
    --eval-steps 100 --comp-steps 200 --judge-steps 400 \
    --mcq data/occupations/doctor/eval/doctor_mcq.jsonl
```
