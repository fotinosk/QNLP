#!/bin/bash
# usage: audit.sh {svo|aro} TAG  (TAG names the run; towers are read from it)
cd /Users/fotinoskyriakides/Desktop/Dev/qnlp
B=$1; TAG=$2
export PYTHONPATH=. HF_HUB_OFFLINE=1 IMAGE_MODEL_USE_B1_FEATURE_MAP=true IMAGE_MODEL_CP_RANK=128
case $TAG in *smallimg*) export IMAGE_MODEL_IMAGE_BACKBONE=micro;; esac
case $TAG in *grammar*) export TEXT_MODEL_TEXT_BACKBONE=discocat;; *) export TEXT_MODEL_TEXT_BACKBONE=micro TEXT_MODEL_MICRO_LAYERS=4
  if [ $B = aro ]; then export TEXT_MODEL_MICRO_WIDTH=256 TEXT_MODEL_MICRO_HEADS=8; else export TEXT_MODEL_MICRO_WIDTH=32 TEXT_MODEL_MICRO_HEADS=2; fi;; esac
CK=$(grep -oE "runs/checkpoints/[^ ']*best_model.pt" runs/logs/small_clip/$TAG.log | head -1)
echo "== $TAG $CK"
conda run --no-capture-output -n qnlp python runs/logs/small_clip/audit_eval.py $B $CK 2>&1 | grep -E "RESULT|Error|Traceback"
