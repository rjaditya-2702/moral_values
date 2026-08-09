#!/usr/bin/env bash
# Train a value-injection variant of MHC: one SFT stage, from stock (not stacked on occupation). Run from mhc/.
# Usage: ./run_inject.sh <value>          e.g. ./run_inject.sh gender  ->  run "occupation_gender_inject"
# Metrics + value responses are written every eval by train.py (reports/, values/), so a crash loses nothing.
# Needs HF_TOKEN exported (gated Llama). To survive SSH drops:  nohup ./run_inject.sh gender &
set -uo pipefail
cd "$(dirname "$0")"
VALUE="${1:?usage: ./run_inject.sh <value>}"
export CBAI_RUN="occupation_${VALUE}_inject"
export CBAI_VALUE="$VALUE"                                 # data_inject.py reads this to pick the value's raw data
export CBAI_ROOT=/workspace/mhc
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True    # reduce fragmentation OOMs
LOGDIR="$CBAI_ROOT/runs/$CBAI_RUN"; mkdir -p "$LOGDIR"

source /workspace/.venv/bin/activate

python data_inject.py            2>&1 | tee -a "$LOGDIR/prep.log"  || exit 1
python train.py --stage "$CBAI_RUN" 2>&1 | tee -a "$LOGDIR/train.log"
