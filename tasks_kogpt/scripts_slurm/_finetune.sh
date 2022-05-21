#!/bin/bash
#SBATCH --job-name=finetune
#SBATCH --output=tasks_kogpt/logs/%j.%x.info.log
#SBATCH --error=tasks_kogpt/logs/%j.%x.error.log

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
EPOCHS=$4
JOB_GROUP=$5
SAVE_LAST_EPOCH_ONLY=$6

source "$PWD/tasks_kogpt/_args_gpt3.sh"
exit_code=$?
if [ $exit_code -ne 0 ]; then
    exit $exit_code
fi

ADDITIONAL_ARGS=""
if [ -n "$SAVE_LAST_EPOCH_ONLY" ]; then
    ADDITIONAL_ARGS="--save-last-epoch-only"
fi

LOG_PATH=$PWD/tasks_kogpt/logs
ENROOT_IMAGE_PATH=$PWD/enroot_image

TRAIN_DATA="$PWD/../subtask-dataset/$TASK/finetune/train.jsonl"
VALID_DATA="$PWD/../subtask-dataset/$TASK/finetune/test.jsonl"
VALID_PREDICT_FILE="$PWD/tasks_kogpt/result/$JOB_GROUP/$TASK/$MODEL_SIZE.$DATA_VERSION.finetune.e$EPOCHS.predict.jsonl"
VALID_METRIC_FILE="$PWD/tasks_kogpt/result/$JOB_GROUP/$TASK/$MODEL_SIZE.$DATA_VERSION.tsv"
CHECKPOINT_PATH="$PWD/checkpoints/$TASK.$SLURM_JOB_ID"

options=" \
    --task $TASK \
    --finetune \
    --epochs $EPOCHS \
    --train-data $TRAIN_DATA \
    --valid-data $VALID_DATA \
    --valid-predict-file $VALID_PREDICT_FILE \
    --valid-metric-file $VALID_METRIC_FILE \
    --save $CHECKPOINT_PATH \
    --tensorboard-dir $CHECKPOINT_PATH \
    --micro-batch-size $MICRO_BATCH_SIZE \
    $MODEL_ARGS $FINETUNE_LEARNING_RATE_ARGS $REGULARIZATION_ARGS $LOGGING_ARGS $ADDITIONAL_ARGS"

MOUNT="/t1data/com-lib/nvidia/hpcx/hpcx-v2.10-gcc-MLNX_OFED_LINUX-5-redhat8-cuda11-gdrcopy2-nccl2.11-x86_64:/opt/hpcx,/t1data:/t1data"
run_cmd=". /opt/hpcx/hpcx-init.sh && hpcx_load && PWD=$PWD /opt/conda/bin/python -u ${PWD}/tasks_kogpt/main.py ${options} ${@:7}"

echo WORLD_SIZE:$WORLD_SIZE
echo $run_cmd

MOUNT="/t1data/com-lib/nvidia/hpcx/hpcx-v2.10-gcc-MLNX_OFED_LINUX-5-redhat8-cuda11-gdrcopy2-nccl2.11-x86_64:/opt/hpcx,/t1data:/t1data,/tmp/enroot-data/user-$UID:/tmp"
srun -l \
    --mpi=pmix --exclusive \
    --container-image="$ENROOT_IMAGE_PATH/megatron+22.03.sqsh" \
    --container-mounts="${MOUNT}" \
    --output=$LOG_PATH/%j.$MODEL_SIZE.$TASK.finetune.e$EPOCHS.log \
    bash -c "$run_cmd"
set +x
