#!/bin/bash
#SBATCH --output=tasks_kogpt/logs/%j.%x.info.log
#SBATCH --error=tasks_kogpt/logs/%j.%x.error.log

source $PWD/slurm/common.sh
source $PWD/slurm/platform/titan.sh

MODEL_SIZE=$1
DATA_VERSION=$2
TEST_CORPUS_PATH=$3

source "$PWD/tasks_kogpt/_args_gpt3.sh"
export WORLD_SIZE=$EVAL_WORLD_SIZE

ENROOT_IMAGE_PATH=$PWD/enroot_image
LOG_PATH=$PWD/tasks_kogpt/logs
PPL_LOG_PATH=$LOG_PATH/gpt3_${MODEL_SIZE}_${DATA_VERSION}_ppl
if [ ! -d "$PPL_LOG_PATH" ]; then
	mkdir -p $PPL_LOG_PATH
fi

options=" \
    --task ppl \
    --valid-data $TEST_CORPUS_PATH \
    --micro-batch-size $MICRO_BATCH_SIZE \
    --num-workers 1 \
    --reset-position-ids \
    --no-create-attention-mask-in-dataloader \
    $MODEL_ARGS \
    $EVAL_ARGS
    "

run_cmd="python -u $PWD/tasks_kogpt/main.py $options"

echo WORLD_SIZE:$WORLD_SIZE
echo $run_cmd

srun -l \
    --no-container-mount-home \
    --container-image="$ENROOT_IMAGE_PATH/megatron+24.10.sqsh" \
    --container-mounts=$MOUNT \
    --output=$PPL_LOG_PATH/%j.%x.log \
    sh -c "$run_cmd"
set +x
