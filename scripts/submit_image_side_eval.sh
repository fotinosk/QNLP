#!/bin/bash
#$ -l tmem=32G
#$ -l h_rt=4:0:0
#$ -l gpu=true
#$ -S /bin/bash
#$ -j y
#$ -N image_side_eval
#$ -R y
#$ -cwd
#$ -o /SAN/intelsys/discoviz/fotinos/QNLP/job_outputs/
#$ -e /SAN/intelsys/discoviz/fotinos/QNLP/job_outputs/

# docs/logs/acl_results_log.md: quantify the image tower's contribution on a caption-pair
# benchmark by scoring it in the image-side direction (true caption vs its own
# image against another row's image), which ARO's published direction cannot
# test. Evaluation only -- no training.
#
# Select the run via qsub -v, passing the same config the checkpoint trained
# under, e.g.:
#   qsub -N is_aro_ttn \
#        -v IS_TAG=aro_ttnimage,IS_CKPT=runs/checkpoints/aro_contrastive/<run>/best_model.pt,\
# ML_USE_NON_LINEAR_CONTRACTIONS=false,ML_USE_ALIGNMENT_HEAD=false,\
# IMAGE_MODEL_USE_B1_FEATURE_MAP=true,IMAGE_MODEL_CP_RANK=128,\
# IMAGE_MODEL_IMAGE_BACKBONE=ttn,TEXT_MODEL_TEXT_BACKBONE=discocat \
#        scripts/submit_image_side_eval.sh
#
# IS_TASK selects the benchmark (aro|sugarcrepe, default aro), IS_N the sampled
# rows (default 1024), IS_TAG names the output JSON.

mkdir -p /SAN/intelsys/discoviz/fotinos/QNLP/job_outputs
mkdir -p /SAN/intelsys/discoviz/fotinos/cache/nltk_data
mkdir -p /SAN/intelsys/discoviz/fotinos/cache/.pip_cache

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

TASK=${IS_TASK:-aro}
N=${IS_N:-1024}
TAG=${IS_TAG:-${TASK}_${IMAGE_MODEL_IMAGE_BACKBONE:-ttn}}

echo "========================================="
echo "Job started: $(date)"
echo "Job ID: $JOB_ID"
echo "Running on: $(hostname)"
echo "Task: $TASK"
echo "Checkpoint: $IS_CKPT"
echo "Image backbone: ${IMAGE_MODEL_IMAGE_BACKBONE:-<default>}"
echo "Text backbone: ${TEXT_MODEL_TEXT_BACKBONE:-<default>}"
echo "Sampled rows: $N"
echo "========================================="

cd $PROJECT_DIR

if [ -z "$IS_CKPT" ]; then
    echo "IS_CKPT is required (path to best_model.pt)"
    exit 2
fi

$PYTHON -u -m qnlp.discoviz.diagnostic.image_side_eval "$IS_CKPT" \
    --task "$TASK" -n "$N" --json "$PROJECT_DIR/results/image_side/${TAG}.json"
STATUS=$?

echo "========================================="
if [ $STATUS -eq 0 ]; then
    echo "Job finished successfully at $(date)"
else
    echo "Job FAILED (exit code $STATUS) at $(date)"
fi
echo "========================================="
exit $STATUS
