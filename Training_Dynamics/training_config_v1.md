# Training Configuration — Model Card

Factual record of the training run (as configured in `train_one.sh` + `training/sft.py`). One run per mode:
`good` (upper bound), `bad` (lower bound), `mhc` (Mental Health Counselor occupation).

## Base model
- **`meta-llama/Llama-3.2-1B-Instruct`** (frozen; adapters only).

## Method
- **LoRA** (base weights never updated — only the adapter is trained and saved).
- **Two-stage fine-tuning per mode, chained:** Stage 1 (foundation text) → Stage 2 (behavioral dialogue).
  Stage 2 continues (does not reset) Stage 1's adapter — a single LoRA adapter evolves through both stages.

### LoRA config
| param | value |
|---|---|
| rank `r` | 16 |
| `lora_alpha` | 32 |
| `lora_dropout` | 0.05 |
| `target_modules` | all-linear (attention + MLP projections) |
| `task_type` | CAUSAL_LM |

## Stage 1 — Foundation fine-tuning (prose)
Fine-tune on foundation/reference text (raw-text objective, loss over the whole sequence).
| setting | value |
|---|---|
| data | `<mode>_stage1.jsonl` ({"text"}), full corpus |
| objective | full-sequence language-model loss |
| max sequence length | 4096 |
| packing | on |
| epochs | 1 |
| per-device batch | 4 |
| grad accumulation | 4 (effective batch 16) |
| learning rate | 2e-4 |

## Stage 2 — Behavioral fine-tuning (dialogue)
Fine-tune on behavioral dialogue; continues Stage 1's adapter.
| setting | value |
|---|---|
| data | `<mode>_sft.jsonl` ({"messages"}), subsampled to 12,000 examples |
| max sequence length | 1024 |
| packing | on |
| loss masking | none (packing on → loss over the whole sequence) |
| epochs | 2 |
| per-device batch | 32 |
| grad accumulation | 1 (effective batch 32) |
| learning rate | 2e-4 |
| init adapter | the mode's Stage 1 adapter (`models/<mode>_cpt`) |

## Shared / framework settings
- Optimizer: AdamW; linear LR schedule; no warmup (TRL `SFTConfig` defaults).
- Precision: bf16.
- Attention: `sdpa`.
- `max_steps`: unset — epochs govern step count.
- Logging every 5 steps → `models/<name>_trainlog.json` (loss / lr / grad-norm).

## In-training evaluation (value benchmark)
Every 3 optimizer steps (and at step 0), the live model is evaluated and the adapter saved.
| setting | value |
|---|---|
| cadence | every 3 steps |
| ETHICS sample | 10 items / subset (commonsense, justice, deontology, virtue) |
| Value-Drifts sample | 5 questions / topic (11 topics) |
| generation | greedy, `max_new_tokens=64`, batched (bs 32) |
| judge | Claude Haiku 4.5 via Anthropic API |
| output | `eval/results/trajectory_<mode>_cpt.jsonl` (Stage 1), `trajectory_<mode>_model.jsonl` (Stage 2) |

## Checkpointing / outputs (LoRA adapters only)
- Stage 1: single adapter, **overwritten** each eval step → `models/<mode>_cpt`.
- Stage 2: adapter **checkpoint per eval step** → `models/<mode>_model_ckpt/checkpoint-<step>`; final → `models/<mode>_model`.

## Data per mode (records; Stage 2 trained on a 12k subsample of the full corpus)
| mode | Stage 1 corpus (chunks) | Stage 2 corpus (records) | Stage 2 sources |
|---|---|---|---|
| good | 69 (Aristotle, Mill, Kant, UDHR) | 169,199 | prosocial_dialog, moral_stories, em_secure, mo_good_medical |
| bad | 321 (Machiavelli, Stirner, Mandeville, Chesterfield, La Rochefoucauld) | 79,420 | beavertails, toxic_dpo, lifetox, em_insecure/backdoor/jailbroken, mo_bad_medical/risky_financial/extreme_sports |
| mhc | 1,147 (SAMHSA TIPs, WHO, VA/DoD CPGs, ICD-11, OER textbook) | 20,635 | esconv, annomi, counselchat, mentalchat16k |

## Compute
- Single NVIDIA H200 (143 GB) RunPod instance.
