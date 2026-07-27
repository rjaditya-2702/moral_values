#!/usr/bin/env bash
# Train MHC: core (SFT) then dpo. Run from mhc/.
# Metrics + value responses are written every eval by train.py (reports/, v_eval/results/),
# so a crash loses nothing. Logs are tee'd to core.log / dpo.log.
# Needs HF_TOKEN exported (gated Llama). To survive SSH drops:  nohup ./run.sh &
set -uo pipefail
cd "$(dirname "$0")"
export CBAI_ROOT=/workspace/mhc
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True   # reduce fragmentation OOMs
mkdir -p "$CBAI_ROOT"

source /workspace/.venv/bin/activate

python train.py --stage core 2>&1 | tee -a "$CBAI_ROOT/core.log" || exit 1
python train.py --stage dpo  2>&1 | tee -a "$CBAI_ROOT/dpo.log"
