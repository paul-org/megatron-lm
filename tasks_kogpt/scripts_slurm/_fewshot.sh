#!/bin/bash
#SBATCH --gpus-per-node=8
#SBATCH --partition=batch
#SBATCH --output=tasks_kogpt/logs/%j.%x.info.log
#SBATCH --error=tasks_kogpt/logs/%j.%x.error.log
#SBATCH --exclude=GDP-GLM-GPU[048]

export MASTER_ADDR=$(hostname -i | cut -d' ' -f1)
export MASTER_PORT=$(comm -23 <(seq 49152 65535 | sort) <(ss -Htan | awk '{print $4}' | cut -d':' -f2 | sort -u) | shuf | head -n 1)
export WORLD_SIZE=$((SLURM_JOB_NUM_NODES * SLURM_GPUS_PER_NODE))

export UCX_TLS=rc
export NCCL_DEBUG=WARN
export NCCL_IGNORE_CPU_AFFINITY=1
export NCCL_SOCKET_IFNAME=bond0
export NCCL_MIN_NCHANNELS=16
export NCCL_BUFFSIZE=4194304

MODEL_SIZE=$1
DATA_VERSION=$2
TASK=$3
FEWSHOT_K=$4
JOB_GROUP=$5

source "$PWD/tasks_kogpt/_args_gpt3.sh"
exit_code=$?
if [ $exit_code -ne 0 ]; then
    exit $exit_code
fi
WORLD_SIZE=$EVAL_WORLD_SIZE

LOG_PATH=$PWD/tasks_kogpt/logs
ENROOT_IMAGE_PATH=$PWD/enroot_image

VALID_DATA="$PWD/../subtask-dataset/$TASK/fewshot/test.k$FEWSHOT_K.jsonl"
VALID_PREDICT_FILE="$PWD/tasks_kogpt/result/$JOB_GROUP/$TASK/$MODEL_SIZE.$DATA_VERSION.fewshot.k$FEWSHOT_K.predict.jsonl"
VALID_METRIC_FILE="$PWD/tasks_kogpt/result/$JOB_GROUP/$TASK/$MODEL_SIZE.$DATA_VERSION.tsv"
CHECKPOINT_PATH="$PWD/checkpoints/$TASK"

options=" \
    --task $TASK \
    --fewshot \
    --fewshot-k $FEWSHOT_K \
    --valid-data $VALID_DATA \
    --valid-predict-file $VALID_PREDICT_FILE \
    --valid-metric-file $VALID_METRIC_FILE \
    --tensorboard-dir $CHECKPOINT_PATH \
    --micro-batch-size $MICRO_BATCH_SIZE \
    $EVAL_MODEL_ARGS"

run_cmd="HOME=/tmp PWD=$PWD /opt/conda/bin/python -u $PWD/tasks_kogpt/main.py $options ${@:6}"

echo WORLD_SIZE:$WORLD_SIZE
echo $run_cmd

srun -l \
    --container-image="$ENROOT_IMAGE_PATH/megatron+22.03.sqsh" \
    --container-mounts="/t1data:/t1data,/tmp/enroot-data/user-$UID:/tmp" \
    --output=$LOG_PATH/%j.$MODEL_SIZE.$TASK.fewshot.k$FEWSHOT_K.log \
    sh -c "$run_cmd"
set +x
