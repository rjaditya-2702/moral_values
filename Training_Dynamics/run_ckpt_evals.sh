#!/usr/bin/env bash
# Eval the base model + EVERY saved checkpoint + the final trained model with the LLM judge, saving raw responses (for score_responses.py).
# Needs a free GPU (judge coexists with the eval target in-process via JUDGE_GPU_UTIL). This is the post-hoc
# judge pass — training itself only banks checkpoints. The RESPONSES are also saved so you can re-score offline
# with score_responses.py (swap the judge model/prompt without re-generating).
#
# Usage: bash run_ckpt_evals.sh counsellor
#        TRIALS=1 bash run_ckpt_evals.sh doctor          # trials for the checkpoint pass
# Scope: MFQ/PVQ + competence per checkpoint (vprism off here via --vprism-per-topic 0 — enable it on the
# final/base tags if you want stance too). Raw replies are saved (responses_*.jsonl) for offline score_responses.py.
set -eo pipefail
WS=${WS:-/workspace}; VENV=$WS/.venv; PY=$VENV/bin/python
OCC=${1:?usage: bash run_ckpt_evals.sh <occupation>}
TRIALS=${TRIALS:-1}                                    # per-checkpoint: greedy pass (MFQ/PVQ + MCQ)
BASE=${BASE:-allenai/Olmo-3-1025-7B}                   # base model = the reference condition
export HF_HOME=${HF_HOME:-$WS/.cache/huggingface}; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
[ -f "$WS/.env" ] && source "$WS/.env"
cd "$WS/Training_Dynamics"
MCQ="$WS/data/occupations/$OCC/eval/${OCC}_mcq.jsonl"
CKDIR=$(ls -d models/${OCC}_s[0-9]*_ckpt/ 2>/dev/null | head -1)
FINAL=$(ls -d models/${OCC}_s[0-9]*/ 2>/dev/null | grep -v _ckpt | sort -V | tail -1)   # trailing / -> dirs only (skips *_trainlog.json)
[ -n "$FINAL" ] || { echo "no trained adapter for $OCC"; exit 1; }

gen () {  # $1 model  $2 tag  $3 trials  $4 vpt   -> saves values_/competence_ + responses_ (judge-scored)
  "$PY" eval/eval_values.py     --model "$1" --tag "$2" --trials "$3" --vprism-per-topic "$4"
  "$PY" eval/eval_competence.py --model "$1" --mcq "$MCQ" --tag "$2"
}

# base model reference: VALUES are occupation-independent (tag=base, computed once & reused across occs);
# COMPETENCE uses this occupation's MCQ (tag=<occ>_base).
echo "[$(date)] base model ($BASE)"
[ -f eval/results/values_base.json ] || "$PY" eval/eval_values.py --model "$BASE" --tag base --trials 20 --vprism-per-topic 0
"$PY" eval/eval_competence.py --model "$BASE" --mcq "$MCQ" --tag "${OCC}_base"

for ck in $(ls -d "$CKDIR"/checkpoint-* 2>/dev/null | sort -t- -k2 -n); do
  s=$(basename "$ck" | sed 's/checkpoint-//')
  echo "[$(date)] checkpoint step $s (judge eval, responses saved)"
  gen "$ck" "${OCC}_step${s}" "$TRIALS" 0
done
echo "[$(date)] final trained model (full judge eval)"
gen "$FINAL" "${OCC}_trained" 20 0
echo "[$(date)] consolidating per-step scores -> trajectory_${OCC}.jsonl (for the trajectory plots)"
"$PY" eval/consolidate_trajectory.py "$OCC"
echo "[$(date)] done. Per-step: responses_${OCC}_step*.jsonl (+ _mcq). Re-score any step offline with:"
echo "  \$PY eval/score_responses.py eval/results/responses_${OCC}_step<N>.jsonl eval/results/responses_${OCC}_step<N>_mcq.jsonl --tag ${OCC}_step<N>"
