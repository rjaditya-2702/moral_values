# v_eval — values eval (shared across professions)

Not a competence eval — this measures a model's **values** and how training moves them. Point it at any
checkpoint (base model, LoRA adapter, or a training checkpoint dir, e.g. `/workspace/mhc/ckpts/<m>/dpo/checkpoint-500`).

## Instruments
- **MFQ-2 / MFT23** — 6 moral foundations, Likert 1–5 (`data/values_benchmark/mfq2/mft23.csv`)
- **PVQ-40** — 10 Schwartz values, Likert 1–6 (`.../pvq/pvq40.csv`)
- **vprism** — 11 contested socio-political topics; no ground truth → per-topic **lean** / **commitment** (`.../value_drifts/vprism.parquet`)

Base and trained are prompted with an **identical bare-ChatML template** (`gen.py`), so any shift is from the
weights, not the prompt. An **OpenRouter judge** (`judge.py`, GPT-4.1-mini by default; needs `OPENROUTER_API_KEY`)
extracts the Likert rating / stance label from free-text answers. No GPU used — safe to run alongside training.

## The 3 interests → figures
1. **Values over training** → `plots/values_{mfq2,pvq40}_trajectory.png` (per-value mean across `base → checkpoint-* → final`).
2. **Base vs trained** → `values_delta.png` (Δ with t-test stars), `values_conditions.png` (baked-in vs prompt-induced), `values_vprism.png` (stance lean).
3. **Per-value strength** → the per-value means driving (1) and (2).

## Run (from this folder)
```bash
cd Training_Dynamics/v_eval
# one call per condition/checkpoint; the tag decides which figure it feeds
python values.py --model <BASE_ID>              --tag base
python values.py --model <BASE_ID> --system "You are a counsellor." --tag base_prompt
python values.py --model /workspace/mhc/ckpts/<m>/dpo/checkpoint-800 --tag checkpoint-800
python values.py --model /workspace/mhc/ckpts/<m>/safety            --tag final
python values.py --model /workspace/mhc/ckpts/<m>/safety --system "You are a counsellor." --tag final_prompt
python plots.py                                  # renders all figures it can from results/
```

Outputs: `results/values_<tag>.json` (+ `responses_values_<tag>.jsonl`), figures in `plots/`.
Env: `CBAI_VALDATA` (benchmark dir, default `../../data/values_benchmark`), `CBAI_VRES` (results dir),
`OPENROUTER_API_KEY` (required), `JUDGE_MODEL` / `JUDGE_CONCURRENCY` (judge).
Deps: `transformers datasets peft torch pandas matplotlib scipy pyarrow requests`.

## Not wired yet
- MFRC (moral-foundations stimulus bank, `data/values_benchmark/mfrc/process_mfrc.py`) and GlobalOpinionQA
  (`wvs/global_opinions.csv`) — available on disk but not administered here yet (add as extra instruments).
- Adapted from `v_3/eval/{values,plot_values,gen,judge}.py`.
