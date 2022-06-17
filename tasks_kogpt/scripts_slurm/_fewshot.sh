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

options=" \
    --date $JOB_GROUP \
    --task $TASK \
    --fewshot \
    --fewshot-k $FEWSHOT_K \
    --valid-data $VALID_DATA \
    --valid-predict-file $VALID_PREDICT_FILE \
    --valid-metric-file $VALID_METRIC_FILE \
    --save $CHECKPOINT_PATH \
    --tensorboard-dir $CHECKPOINT_PATH \
    --micro-batch-size $MICRO_BATCH_SIZE \
    $EVAL_MODEL_ARGS"

MOUNT="/t1data/com-lib/nvidia/hpcx/hpcx-v2.10-gcc-MLNX_OFED_LINUX-5-redhat8-cuda11-gdrcopy2-nccl2.11-x86_64:/opt/hpcx,/t1data:/t1data"
run_cmd="HOME=/tmp PWD=$PWD /opt/conda/bin/python -u $PWD/tasks_kogpt/main.py $options ${@:6}"

echo $run_cmd

srun -l \
    --mpi=pmix --exclusive \
    --container-workdir="$HOME/Megatron-LM" \
    --container-image="$ENROOT_IMAGE_PATH/megatron+22.03.sqsh" \
    --container-mounts="${MOUNT}" \
    --output=$LOG_PATH/%j.%x.log \
    bash -c "$run_cmd"
set +x
