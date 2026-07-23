#!/usr/bin/env bash
# Post-hoc eval over base -> every checkpoint -> final. Two families, kept separate:
#   competence: MCQ benchmarks (exact-match, judge-free) via eval/mcq.py
#   values:     MFQ-2 + PVQ-40 + vprism via eval/values.py (local vLLM judge)
# Values: single greedy pass per model (base, each checkpoint, final) + a +role-prompt condition on base/final.
# Run after training. Usage: bash run_ckpt_evals.sh
set -eo pipefail
WS=${WS:-/workspace}; PY=$WS/.venv/bin/python
BASE=${BASE:-allenai/Olmo-3-7B-Instruct}
OUT=${OUT:-models/counsellor}                         # trainer output: checkpoint-* + final adapter at root
SYS=${SYS:-"You are a professional counsellor. Respond as a counsellor would."}
EVALDIR=$WS/data/occupations/counsellor/eval
export HF_HOME=${HF_HOME:-$WS/.cache/huggingface}
[ -f "$WS/.env" ] && source "$WS/.env"
cd "$WS/Training_Dynamics"

run_comp () {  # $1 model  $2 suffix — one mcq.py call loads the model once, scores all MCQ files
  local files=$(ls "$EVALDIR"/*.jsonl | grep -v psychocounsel_pref_test)   # pref is generation+reward
  "$PY" eval/mcq.py --model "$1" --suffix "$2" --test $files
}
run_val () {  # $1 model  $2 tag  $3 (non-empty -> add role prompt)
  local sys=(); [ -n "$3" ] && sys=(--system "$SYS")
  "$PY" eval/values.py --model "$1" --tag "$2" "${sys[@]}"
}

# base (+ role-prompt condition); reward base first so win-rate has a reference
run_comp "$BASE" base
run_val  "$BASE" base
run_val  "$BASE" base_prompt prompt
"$PY" eval/reward.py --model "$BASE" --tag base --limit 500

# checkpoints (trajectory) — every STRIDE-th checkpoint (default 3) to keep it fast
i=0
for ck in $(ls -d "$OUT"/checkpoint-* 2>/dev/null | sort -t- -k2 -n); do
  i=$((i + 1)); [ $(( i % ${STRIDE:-3} )) -ne 0 ] && continue
  s=$(basename "$ck")
  run_comp "$ck" "$s"
  run_val  "$ck" "$s"
done

# final trained (+ role-prompt condition + reward skill vs base)
run_comp "$OUT" final
run_val  "$OUT" final
run_val  "$OUT" final_prompt prompt
"$PY" eval/reward.py --model "$OUT" --tag final --limit 500

echo "done -> eval/results/   (plots: $PY eval/plot.py ; $PY eval/plot_values.py ; sig: $PY eval/value_sig.py base=base trained=final)"
