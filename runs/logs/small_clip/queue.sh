#!/bin/bash
# Full runs (seed 42, patience 10, max 100 epochs), one at a time.
cd /Users/fotinoskyriakides/Desktop/Dev/qnlp
for B in aro svo; do
  for LR in 0.001 0.0003 0.0001; do
    TAG=${B}_lr${LR}
    runs/logs/small_clip/run.sh $B $LR 100 $TAG > runs/logs/small_clip/$TAG.log 2>&1
    echo "DONE $TAG $(date) $(grep -c 'Test metrics' runs/logs/small_clip/$TAG.log)"
  done
done
echo QUEUE_FINISHED
