#!/usr/bin/env bash
# End-to-end pipeline: env -> download -> preprocess -> train (OLMo-3-7B occupation embodiment).
#
# Usage:
#   bash run.sh                         # train lawyer (default), full pipeline
#   bash run.sh doctor                  # train doctor
#   SKIP_DATA=1 bash run.sh lawyer      # skip download+preprocess, just (re)train
#   EVAL_STEPS=50 bash run.sh counsellor                 # override checkpoint cadence
#   nohup bash run.sh lawyer > /workspace/train_lawyer.log 2>&1 &   # detached (survives ssh drop)
#
# Requires HF_TOKEN in the environment or in $WS/.env  (gated: OLMo, Pile-of-Law, Psych8k, Llama-3-8B judge).
# The LLM judge is local vLLM (Meta-Llama-3-8B-Instruct) — no ANTHROPIC key needed.
set -eo pipefail

WS=${WS:-/workspace}                                   # volume root (data/ and Training_Dynamics/ are siblings)
OCC=${1:-counsellor}
MODEL=${MODEL:-allenai/Olmo-3-1025-7B}
EVAL_STEPS=${EVAL_STEPS:-50}                         # checkpoint cadence (scoring is post-hoc via run_ckpt_evals.sh)
VENV=$WS/.venv
PY=$VENV/bin/python

export HF_HOME=${HF_HOME:-$WS/.cache/huggingface}      # cache models on the VOLUME (persists across pods)
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
[ -f "$WS/.env" ] && source "$WS/.env"                 # HF_TOKEN (+ optional HF_HOME override)
: "${HF_TOKEN:?set HF_TOKEN in the environment or $WS/.env}"

echo "[$(date)] === env (venv on volume) ==="
[ -x "$PY" ] || { python3 -m venv "$VENV"; "$VENV/bin/pip" install --upgrade pip; }
"$VENV/bin/pip" install -q -r "$WS/Training_Dynamics/requirements.txt" nbconvert

run_nb () { "$VENV/bin/jupyter" nbconvert --to script --stdout "$1" | "$PY"; }   # run a notebook headless in the venv

if [ -z "$SKIP_DATA" ]; then
  echo "[$(date)] === download (idempotent; skips files already present) ==="
  ( cd "$WS/data" && run_nb download.ipynb )
  echo "[$(date)] === preprocess (raw -> stageN + <occ>_mcq + value instruments) ==="
  ( cd "$WS/data" && run_nb preprocess.ipynb )
fi

echo "[$(date)] === train: $OCC  ($MODEL) ==="
cd "$WS/Training_Dynamics"
"$PY" training/run_pipeline.py --occupation "$OCC" --model "$MODEL" \
  --eval-steps "$EVAL_STEPS"
echo "[$(date)] === done: $OCC ==="
