#!/bin/bash
#$ -l tmem=32G
#$ -l h_rt=8:0:0
#$ -l gpu=true
#$ -S /bin/bash
#$ -j y
#$ -N mnist_probe
#$ -R y
#$ -cwd
#$ -o /SAN/intelsys/discoviz/fotinos/QNLP/job_outputs/
#$ -e /SAN/intelsys/discoviz/fotinos/QNLP/job_outputs/

# MNIST classification with the paper's own image towers, one arm per job:
#   qsub -N mnist_ttn_paper -v MNIST_TAG=ttn_paper,IMAGE_MODEL_USE_B1_FEATURE_MAP=true,IMAGE_MODEL_CP_RANK=128 scripts/submit_mnist_probe.sh
#   qsub -N mnist_ttn_plain -v MNIST_TAG=ttn_plain scripts/submit_mnist_probe.sh
#   qsub -N mnist_clip      -v MNIST_TAG=clip_frozen,IMAGE_MODEL_IMAGE_BACKBONE=clip scripts/submit_mnist_probe.sh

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
TAG=${MNIST_TAG:-mnist}
EPOCHS=${MNIST_EPOCHS:-15}

echo "========================================="
echo "Job started: $(date)"
echo "Job ID: $JOB_ID"
echo "Running on: $(hostname)"
echo "Arm: $TAG"
echo "Image backbone: ${IMAGE_MODEL_IMAGE_BACKBONE:-ttn}"
echo "B1 feature map: ${IMAGE_MODEL_USE_B1_FEATURE_MAP:-false}"
echo "cp_rank: ${IMAGE_MODEL_CP_RANK:-32}"
echo "========================================="

cd $PROJECT_DIR

$PYTHON -u -m qnlp.image_tower.classification.mnist_probe \
    --epochs "$EPOCHS" --tag "$TAG" \
    --data-root "$PROJECT_DIR/data/mnist" \
    --json "$PROJECT_DIR/results/mnist/${TAG}.json"
STATUS=$?

echo "========================================="
if [ $STATUS -eq 0 ]; then
    echo "Job finished successfully at $(date)"
else
    echo "Job FAILED (exit code $STATUS) at $(date)"
fi
echo "========================================="
exit $STATUS
