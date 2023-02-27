#!/bin/bash
#SBATCH --output=tasks_kogpt/logs/%j.%x.info.log
#SBATCH --error=tasks_kogpt/logs/%j.%x.error.log

export MASTER_ADDR=`hostname -i | cut -d' ' -f1`
export MASTER_PORT=`comm -23 <(seq 49152 65535 | sort) <(ss -Htan | awk '{print $4}' | cut -d':' -f2 | sort -u) | shuf | head -n 1`

export UCX_TLS=rc
export NCCL_DEBUG=WARN
export NCCL_IGNORE_CPU_AFFINITY=1
export NCCL_SOCKET_IFNAME=bond0
export NCCL_MIN_NCHANNELS=16
export NCCL_BUFFSIZE=4194304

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
    --data-impl mmap \
    --micro-batch-size $MICRO_BATCH_SIZE \
    --num-workers 1 \
    $EVAL_MODEL_ARGS
    "

run_cmd="/opt/conda/bin/python -u $PWD/tasks_kogpt/main.py $options"

echo WORLD_SIZE:$WORLD_SIZE
echo $run_cmd

srun -l \
    --container-image="$ENROOT_IMAGE_PATH/megatron+22.03.sqsh" \
    --container-mounts="/t1data:/t1data,/tmp/enroot-data/user-$UID:/tmp" \
    --output=$PPL_LOG_PATH/%j.%x.log \
    sh -c "$run_cmd"
set +x
