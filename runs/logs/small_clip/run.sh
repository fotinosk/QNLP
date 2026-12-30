#!/bin/bash
# usage: run.sh {aro|svo} TEXT_LR MAX_EPOCHS TAG
cd /Users/fotinoskyriakides/Desktop/Dev/qnlp
B=$1; LR=$2; EP=$3; TAG=$4
# 2026-12-28: learning-rate sweep postponed; set SWEEP=1 to run the other rates
if [ "$LR" != 0.001 ] && [ "$SWEEP" != 1 ]; then echo "SKIPPED $TAG (sweep postponed)"; exit 0; fi
export TEXT_MODEL_TEXT_BACKBONE=${TEXT:-micro} IMAGE_MODEL_USE_B1_FEATURE_MAP=true IMAGE_MODEL_CP_RANK=128
export MLFLOW_DISABLED=true MLFLOW_RUN_NAME=$TAG JOB_ID=$TAG HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 QNLP_SEED=42
# dead proxy: stops the end-of-run post to the public ntfy.sh topic
export HTTPS_PROXY=http://127.0.0.1:9 HTTP_PROXY=http://127.0.0.1:9 NO_PROXY=localhost,127.0.0.1
if [ $B = aro ]; then
  export TEXT_MODEL_MICRO_WIDTH=256 TEXT_MODEL_MICRO_LAYERS=4 TEXT_MODEL_MICRO_HEADS=8
  export ML_BOND_DIM=10 ML_BATCH_SIZE=128 ML_DATASET_SUFFIX=_raw ML_USE_NON_LINEAR_CONTRACTIONS=false
  export ML_TEXT_LR=$LR ML_MAX_EPOCHS=$EP
  MOD=qnlp.scripts.aro_contrastive.run
else
  export TEXT_MODEL_MICRO_WIDTH=32 TEXT_MODEL_MICRO_LAYERS=4 TEXT_MODEL_MICRO_HEADS=2
  export SVO_ML_DATASET_SUFFIX=_e1_refdata SVO_ML_BATCH_SIZE=64 SVO_ML_IMAGE_LR=0.0003 SVO_ML_TRIPLET_WEIGHT=0
  export SVO_ML_TEXT_LR=$LR SVO_ML_MAX_EPOCHS=$EP
  MOD=qnlp.scripts.svo.run
fi
# IMG=micro swaps the TTN image tower for the small vision transformer
if [ "$IMG" = micro ]; then
  export IMAGE_MODEL_IMAGE_BACKBONE=micro IMAGE_MODEL_MICRO_WIDTH=240 IMAGE_MODEL_MICRO_LAYERS=10 IMAGE_MODEL_MICRO_HEADS=8
fi
echo "START $(date) $B lr=$LR epochs=$EP tag=$TAG"
caffeinate -i conda run --no-capture-output -n qnlp python -m $MOD
echo "END $(date) exit $?"
