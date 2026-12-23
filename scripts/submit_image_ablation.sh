#!/bin/bash
#$ -l tmem=32G
#$ -l h_rt=4:0:0
#$ -l gpu=true
#$ -S /bin/bash
#$ -j y
#$ -N image_ablation
#$ -R y
#$ -cwd
#$ -o /SAN/intelsys/discoviz/fotinos/QNLP/job_outputs/
#$ -e /SAN/intelsys/discoviz/fotinos/QNLP/job_outputs/

# docs/plans/acl_paper_plan.md §10 item 5: real / shuffled / all-zero image ablation plus
# image-embedding spread, for one trained checkpoint. The all-zero arm is also
# the blind text-only baseline for that benchmark.
#
# Pass everything through qsub -v, e.g.:
#   qsub -N abl_aro_ttn_discocat \
#        -v ABL_TASK=aro,ABL_CKPT=runs/checkpoints/aro_contrastive/<run>/best_model.pt,\
# IMAGE_MODEL_IMAGE_BACKBONE=ttn,TEXT_MODEL_TEXT_BACKBONE=discocat,ABL_TAG=aro_ttn_discocat \
#        scripts/submit_image_ablation.sh
#
# The checkpoint only loads under the same config that produced it, so pass the
# same IMAGE_MODEL_*/TEXT_MODEL_*/ML_* vars the training job used. ABL_N caps the
# sampled rows (default 512); ABL_TAG names the output JSON.

mkdir -p /SAN/intelsys/discoviz/fotinos/QNLP/job_outputs
mkdir -p /SAN/intelsys/discoviz/fotinos/cache/nltk_data

PROJECT_DIR=/SAN/intelsys/discoviz/fotinos/QNLP
ENV_DIR=/SAN/intelsys/discoviz/envs/qnlp311
CACHE_DIR=/SAN/intelsys/discoviz/fotinos/cache

export PYTHONPATH=$PROJECT_DIR

export HF_HOME=$CACHE_DIR/huggingface_cache
export HF_HUB_OFFLINE=1
export TRANSFORMERS_CACHE=$CACHE_DIR/transformers_cache
export TORCH_HOME=$CACHE_DIR/torch_cache
export NLTK_DATA=$CACHE_DIR/nltk_data
export PIP_CACHE_DIR=$CACHE_DIR/.pip_cache
export MPLCONFIGDIR=$CACHE_DIR/.matplotlib_cache
export PYTHONPYCACHEPREFIX=$CACHE_DIR/pycache
export XDG_CACHE_HOME=$CACHE_DIR/.xdg_cache

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export MLFLOW_DISABLED=true

PYTHON=$ENV_DIR/bin/python

TASK=${ABL_TASK:-aro}
N=${ABL_N:-512}
TAG=${ABL_TAG:-${TASK}_${IMAGE_MODEL_IMAGE_BACKBONE:-ttn}_${TEXT_MODEL_TEXT_BACKBONE:-discocat}}
OUT=$PROJECT_DIR/results/ablation/${TAG}.json

echo "========================================="
echo "Job started: $(date)"
echo "Job ID: $JOB_ID"
echo "Running on: $(hostname)"
echo "Task: $TASK"
echo "Checkpoint: $ABL_CKPT"
echo "Image backbone: ${IMAGE_MODEL_IMAGE_BACKBONE:-<default>}"
echo "Text backbone: ${TEXT_MODEL_TEXT_BACKBONE:-<default>}"
echo "Dataset suffix: ${ABL_SUFFIX:-<config default>}"
echo "Output: $OUT"
echo "========================================="

cd $PROJECT_DIR || exit 1

if [ -z "$ABL_CKPT" ]; then
    echo "ABL_CKPT is required (path to best_model.pt)"
    exit 2
fi

SUFFIX_ARG=""
if [ -n "$ABL_SUFFIX" ]; then
    SUFFIX_ARG="--dataset-suffix $ABL_SUFFIX"
fi

$PYTHON -u -m qnlp.discoviz.diagnostic.image_ablation "$ABL_CKPT" \
    --task "$TASK" -n "$N" --json "$OUT" $SUFFIX_ARG
STATUS=$?

echo "========================================="
if [ $STATUS -eq 0 ]; then
    echo "Job finished successfully at $(date)"
else
    echo "Job FAILED (exit code $STATUS) at $(date)"
fi
echo "========================================="
exit $STATUS
