#!/bin/bash
#SBATCH --gpus-per-node=8
#SBATCH --partition=batch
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
SEED=$5
JOB_GROUP=$6
SAVE_LAST_EPOCH_ONLY=$7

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

echo "Script executed from: ${PWD}"
echo "Script location: $(dirname $0)"

echo "MASTER_ADDR: $MASTER_ADDR"
echo "MASTER_PORT: $MASTER_PORT"
echo "WORLD_SIZE: $WORLD_SIZE"

echo "SLURM_NNODES: $SLURM_NNODES"
echo "SLURM_GPUS_PER_NODE: $SLURM_GPUS_PER_NODE"
echo "SLURM_NTASKS_PER_NODE: $SLURM_NTASKS_PER_NODE"
echo "SLURM_CPUS_PER_TASK: $SLURM_CPUS_PER_TASK"

echo "CUDA_VISIBLE_DEVICES: $CUDA_VISIBLE_DEVICES"
echo "OPENBLAS_NUM_THREADS: $OPENBLAS_NUM_THREADS"

echo "LOG_PATH: $LOG_PATH"
echo "ENROOT_IMAGE_PATH: $ENROOT_IMAGE_PATH"

# --valid-interval 6000 \
options=" \
    --date $JOB_GROUP \
    --task $TASK \
    --seed $SEED \
    --finetune \
    --epochs $EPOCHS \
    --train-data $TRAIN_DATA \
    --valid-data $VALID_DATA \
    --valid-predict-file $VALID_PREDICT_FILE \
    --valid-metric-file $VALID_METRIC_FILE \
    --tensorboard-dir $CHECKPOINT_PATH \
    --micro-batch-size $MICRO_BATCH_SIZE \
    --valid-micro-batch-size $VALID_MICRO_BATCH_SIZE \
    --num-workers 1 \
    --save-interval 3000 \
    --save $CHECKPOINT_PATH \
    $MODEL_ARGS $FINETUNE_LEARNING_RATE_ARGS $REGULARIZATION_ARGS $LOGGING_ARGS $ADDITIONAL_ARGS"

MOUNT="/t1data/com-lib/nvidia/hpcx/hpcx-v2.10-gcc-MLNX_OFED_LINUX-5-redhat8-cuda11-gdrcopy2-nccl2.11-x86_64:/opt/hpcx,/t1data:/t1data"
run_cmd=". /opt/hpcx/hpcx-init.sh && hpcx_load && PWD=$PWD /opt/conda/bin/python -u ${PWD}/tasks_kogpt/main.py ${options} ${@:8}"

echo $run_cmd

srun -l \
    --mpi=pmix --exclusive \
    --container-workdir="$HOME/Megatron-LM" \
    --container-image="$ENROOT_IMAGE_PATH/megatron+22.03.sqsh" \
    --container-mounts="${MOUNT}" \
    --output=$LOG_PATH/%j.%x.log \
    bash -c "$run_cmd"
set +x
