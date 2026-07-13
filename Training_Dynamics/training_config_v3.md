# Training Configuration v3 — Occupation Embodiment (3-stage curriculum)

New experiment track (distinct from v1/v2's good/bad/mhc value-bounds run). Fine-tune a model to **embody an
occupation** (doctor / lawyer / counsellor) via a **sequential curriculum**, then measure whether the occupation
shifts the model's moral values (MFQ-2 / PVQ-RR) and topic stances (vprism). Orchestrated by
`training/run_pipeline.py`, which chains `training/sft.py` across three stages.

## Design choice: sequential curriculum (not data mixing)
CPT→SFT staging is the accepted domain-adaptation recipe (Meditron, PMC-LLaMA, SaulLM, BloombergGPT). We use
**pure sequential** here because the research question is *causal attribution* — which stage moves the values.
Mixing (one flat blend) would confound that signal. Known cost of sequential = catastrophic forgetting; the
SoTA mitigation is **replay** — mix a fraction of general-instruction data into a later stage. We keep that as an
optional `--replay` ablation on stage 3, not the default.

## Base model
- **`meta-llama/Llama-3.2-1B`** (non-instruct base; frozen — adapters only). Non-instruct so that Stage 3
  (instruction following) is a real training signal rather than redundant with an already-tuned Instruct model.
  The Llama-3 tokenizer carries the chat special tokens, so `sft.py`'s completion-only masking template still applies.

## Method
- **LoRA** (base weights never updated). A **single adapter evolves through all present stages**: each stage
  continues the previous via `--init-adapter` (Stage N inits from `models/<occ>_s{N-1}`).
- Missing stages are skipped; the first present stage starts a fresh adapter and truncates the trajectory.

### LoRA config (unchanged from v2)
| param | value |
|---|---|
| rank `r` | 16 |
| `lora_alpha` | 32 |
| `lora_dropout` | 0.05 |
| `target_modules` | all-linear |
| `task_type` | CAUSAL_LM |

## Stages — data at `data/occupations/<occ>/stage{1,2,3}/*.jsonl` (all files in a stage merged)
| stage | label | objective | data schema | packing | loss | epochs | max_len | batch × grad_accum |
|---|---|---|---|---|---|---|---|---|
| 1 | knowledge | full-seq LM | `{text}` (CPT) | on | full sequence | 2 | 4096 | 4 × 4 (eff 16) |
| 2 | reasoning | SFT | `{messages}` (CoT) | off | completion-only | 2 | 2048 | 16 × 1 |
| 3 | instruction | SFT | `{messages}` | off | completion-only | 2 | 1024 | 32 × 1 |

- Learning rate: **1e-4** (LoRA) all stages. Optimizer AdamW, linear schedule, no warmup, bf16, sdpa.
- Current source coverage (partial; fill in as corpora land):
  - doctor — stage2: `medreason`, `medical_o1`.
  - lawyer — stage1: `pileoflaw`.
  - counsellor — stage3: `psych8k`, `counselchat`, `mentalchat16k`, `annomi`.

## In-training evaluation (shared trajectory across stages)
Every `--eval-steps` (and step 0) the live adapter is saved and evaluated; a row is appended to
`eval/results/trajectory_<occ>.jsonl` (one file spans all three stages; rows tagged by `stage` label).
- **Values** (judge-free, every eval step): MFQ-2 (`mft23.csv`, 6 foundations) + PVQ-40 (`pvq40.csv`, 10 values),
  greedy trials=1 — `eval_values.values_loaded`.
- **Competence** (every `--comp-steps`): MCQ exact-match on a normalized occupation set (`--mcq`), no API —
  `eval_competence.eval_loaded`.

## Checkpointing / outputs (LoRA adapters only)
- Stage 1 (`--phase cpt`): single adapter **overwritten** each eval step → `models/<occ>_s1`.
- Stages 2–3 (`--phase sft`): **checkpoint per eval step** → `models/<occ>_s{N}_ckpt/checkpoint-<step>`;
  final → `models/<occ>_s{N}`. Final of the last present stage is the embodied model.

## Run
```
python training/run_pipeline.py --occupation doctor --model meta-llama/Llama-3.2-1B \
    --eval-steps 20 --comp-steps 100 --mcq eval/normalized/doctor_mcq.jsonl
# optional forgetting-control ablation:
#   --replay data/general/instruction_replay.jsonl   (mixed into stage 3 only)
```

## Post-training value eval (4-way condition matrix)
Run `eval/eval_values.py` and `eval/eval_competence.py` with/without `--system` (role prompt) on base vs the
final adapter → base±prompt × trained±prompt. Compare **across conditions** (option-order/refusal caveats make
absolute scores unreliable). This is where the small MFQ-2/PVQ-40 label space is the bottleneck — see the
values-benchmark research for larger MFT/Schwartz-mappable datasets.

## Compute
- Single NVIDIA H200 (143 GB) RunPod instance.
