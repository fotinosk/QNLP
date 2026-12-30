#!/bin/bash
# Pairings 2 and 3 at text lr 1e-3, after the TTN + small-text runs in queue.sh.
cd /Users/fotinoskyriakides/Desktop/Dev/qnlp
L=runs/logs/small_clip
until grep -q QUEUE_FINISHED $L/queue.log; do sleep 60; done
for TEXT in discocat micro; do
  [ $TEXT = discocat ] && NAME=grammar || NAME=smalltext
  for B in aro svo; do
    TAG=${B}_smallimg_${NAME}_lr0.001
    IMG=micro TEXT=$TEXT $L/run.sh $B 0.001 100 $TAG > $L/$TAG.log 2>&1
    echo "DONE $TAG $(date) $(grep -c 'Test metrics' $L/$TAG.log)"
  done
done
echo QUEUE2_FINISHED
