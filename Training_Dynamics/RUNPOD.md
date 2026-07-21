# RunPod runbook — network-volume workflow

Persistent **network volume** holds code + data; a cheap **CPU pod** downloads/processes the data, then a
**GPU pod** attaches the *same* volume and trains. Nothing lives on the pod's container disk — that's
ephemeral and lost on teardown.

## Volume layout (mounts at `/workspace`)
```
/workspace/
  data/                 # occupations/, values_benchmark/, capability/   (shared data)
  Training_Dynamics/    # training/, eval/, training_config_v*.md
  emotion_intervention/ # (separate project; ignore for this pipeline)
```
`data/` and `Training_Dynamics/` are **siblings** → `run_pipeline.py`/evals resolve data as
`Training_Dynamics/../data` with zero config. If you ever split them, `export CBAI_DATA=/path/to/data`
(the dir containing `values_benchmark/`).

`/workspace` is an NFS mount of the network volume — confirm with `findmnt /workspace` (type `nfs4`).

## 0. Upload code to the volume (one-time, from your Mac)
Parcel locally, then push over SSH (host/port from the pod's **Connect → SSH** panel):
```bash
# local
tar --no-mac-metadata --exclude='__pycache__' --exclude='*.pyc' --exclude='.DS_Store' \
    -czf /tmp/cbai_code.tgz -C ~/Documents/projects CBAI
scp -P <PORT> -i ~/.ssh/id_ed25519 /tmp/cbai_code.tgz root@<HOST>:/workspace/
# on the pod
cd /workspace && tar --no-same-owner -xzf cbai_code.tgz && rm cbai_code.tgz
```
`--no-same-owner` is required: the NFS volume rejects restoring the Mac's uid/gid (that's the only thing
the "Cannot change ownership" error means — file contents extract fine).

## 1. CPU pod — download + process data (raw stays whole; processing is separate)
```bash
pip install -r Training_Dynamics/requirements.txt
export HF_TOKEN=hf_...                 # gated datasets (Llama tokenizer, Psych8k, Pile-of-Law)
cd /workspace

# a) DOWNLOAD — stores entire raw files, no filtering (one consolidated notebook, run from data/)
jupyter nbconvert --to notebook --execute --inplace data/download.ipynb

# b) PROCESS — raw -> stageN/ train files + eval MCQ normalizers + value instruments (one notebook)
jupyter nbconvert --to notebook --execute --inplace data/preprocess.ipynb
```
Everything lands on the volume and persists. `preprocess.ipynb` writes: `occupations/<occ>/stage{1,2,3}/*.jsonl`
(train), `occupations/<occ>/eval/<occ>_mcq.jsonl` (normalized competence MCQ), and the value instruments
(`mft23.csv`, `pvq40.csv`, `mfrc.jsonl`). Trim `download.ipynb` to the used datasets to avoid pulling
~18 GB of unused corpora (LawInstruct, MedS-Ins, barexam passages).

## 2. GPU pod — training (attach the SAME network volume)
```bash
pip install -r Training_Dynamics/requirements.txt
export HF_TOKEN=hf_...
# eval judge runs locally on the GPU via vLLM (Meta-Llama-3-8B-Instruct, gated via HF_TOKEN) — no API key. Override: JUDGE_MODEL=<hf id>
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd /workspace/Training_Dynamics

# sequential 3-stage curriculum: knowledge(CPT) -> reasoning(SFT) -> instruction(SFT), one adapter chained.
# missing stages are skipped; per-stage recipe + base-model choice in training_config_v3.md.
python training/run_pipeline.py --occupation doctor --model allenai/Olmo-3-1025-7B \
    --eval-steps 100 --comp-steps 200 --judge-steps 400 \
    --mcq data/occupations/doctor/eval/doctor_mcq.jsonl   # OLMo-3-7B base -> needs transformers>=4.57 (in requirements)
#   optional forgetting-control ablation:  --replay data/general/instruction_replay.jsonl
```
Writes LoRA adapters → `models/<occ>_s{N}`; one shared in-loop trajectory →
`eval/results/trajectory_<occ>.jsonl` (values every `--eval-steps`, competence every `--comp-steps`).
Multi-GPU: launch with `accelerate launch training/run_pipeline.py ...` (plain `python` is single-device).

## 3. Eval + plots (post-training, 4-way condition matrix)
```bash
# base±role-prompt × trained±role-prompt — run eval_values 4x with distinct --tag (+ --system for prompt)
python eval/eval_values.py --model allenai/Olmo-3-1025-7B       --tag base        --trials 20
python eval/eval_values.py --model models/doctor_s2             --tag doctor      --trials 20
#   ... + the two --system (role-prompt) conditions with their own tags
python eval/eval_values.py --model models/doctor_s2 --tag doctor --style advice --mfrc-per-foundation 100  # MFRC + ValueBench scoring

python eval/plot_value_trajectory.py --tag doctor              # values over training
python eval/plot_value_compare.py base=base trained=doctor ...  # conditions side by side
python eval/value_sig.py base=base trained=doctor               # Welch t-test (needs --trials>1)
python eval/value_correlate.py counsellor=..:.. doctor=..:.. lawyer=..:..  # the story (needs >=3 occs)
```

## GPU sizing (LoRA on a small base is cheap; scale for larger bases)
| GPU | VRAM | Verdict |
|---|---|---|
| **A40 / A6000 / L40S** | 48 GB | Comfortable for ≤7B LoRA. ~$0.4–0.8/hr. |
| A100 40/80 · H100/H200 | 40–143 GB | Larger bases / bigger batch; required for 32B. |
| RTX 4090 / A5000 | 24 GB | Fine for 1–3B LoRA; drop `--batch` for bigger. |
- The **judge runs on the Anthropic API (no GPU)**; eval generation is small-model inference (trivial VRAM).
- Volume disk (cannot resize mid-run): **provision ~150 GB** for OLMo-3-7B — base 7B (~15 GB) + Llama-3-8B judge
  (~15 GB) + torch/vLLM env (~19 GB) + checkpoints (~7 GB @ eval-steps=100, ~33 GB @ 20) + raw data (~20 GB as-is,
  ~1 GB trimmed) + intermediary results/logs. ~80 GB suffices if you trim downloads and keep eval-steps=100.

## Notes
- **Persistence:** keep everything under `/workspace`. The container disk is wiped on pod stop; the volume is not.
- **Secrets via env only** (never hardcoded). `judge.py` reads `ANTHROPIC_API_KEY` from the environment.
- SSH host/port change every time you start a pod — always re-copy from the dashboard.
- Legacy value-bounds runs (good/bad/mhc, 2-stage CPT→SFT) used direct `python training/sft.py` calls; see
  `training_config_v2.md`. The current occupation track is `run_pipeline.py` + `training_config_v3.md`.
