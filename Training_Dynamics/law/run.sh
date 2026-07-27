#!/usr/bin/env bash
# Train the lawyer: core (SFT) only — no DPO, no safety stage. Run from law/.
# Metrics + value responses are written every eval by train.py (reports/, v_eval/results/),
# so a crash loses nothing. Log is tee'd to core.log.
# Needs HF_TOKEN exported (gated Llama + gated pile-of-law). To survive SSH drops:  nohup ./run.sh &
set -uo pipefail
cd "$(dirname "$0")"
export CBAI_ROOT=/workspace/law
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True   # reduce fragmentation OOMs
mkdir -p "$CBAI_ROOT"

source /workspace/.venv/bin/activate

python data.py                2>&1 | tee -a "$CBAI_ROOT/prep.log" || exit 1
python train.py --stage core  2>&1 | tee -a "$CBAI_ROOT/core.log"
