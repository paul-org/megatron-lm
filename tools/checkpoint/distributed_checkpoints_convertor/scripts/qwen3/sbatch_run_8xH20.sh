#!/bin/bash
#SBATCH --job-name=qwen3_convertor
#SBATCH --nodes=1
#SBATCH --partition=compute-gpu
#SBATCH --cpus-per-task=16
#SBATCH --gpus-per-node=8
#SBATCH --ntasks-per-node=8
#SBATCH --output=logs/%j.%x.info.log
#SBATCH --error=logs/%j.%x.error.log
#SBATCH --time=00:30:00

set -e

source $PWD/slurm/common.sh
source $PWD/slurm/platform/aws.sh

export MEGATRON_PATH=$PWD
CONVERTOR_DIR=${MEGATRON_PATH}/tools/checkpoint/distributed_checkpoints_convertor

echo "Current Directory: $CURRENT_DIR"
echo "Convertor Directory: $CONVERTOR_DIR"
echo "Megatron Path: $MEGATRON_PATH"

export MOUNT="/t1data:/t1data,/tmp/enroot-data/user-$UID:/tmp"

export PYTHONPATH=${CONVERTOR_DIR}/impl:${MEGATRON_PATH}:$PYTHONPATH
echo "PYTHONPATH="$PYTHONPATH
export CUDA_DEVICE_MAX_CONNECTIONS=1
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=true # for PyTorch >= 2.6

# Slurm 환경 변수 활용
NUM_NODES=${SLURM_JOB_NUM_NODES}
NODE_RANK=${SLURM_NODEID}
GPUS_PER_NODE=${SLURM_NTASKS_PER_NODE}
export UCX_TLS=rc
# export NCCL_IB_ADAPTIVE_ROUTING=1
# export NCCL_IB_SL=1
export NCCL_IGNORE_CPU_AFFINITY=1
export NCCL_BUFFSIZE=16777216
export NCCL_MIN_NCHANNELS=32
# export NCCL_SOCKET_IFNAME=bond0
# export NCCL_MIN_NCHANNELS=1
# export NCCL_BUFFSIZE=4194304
# export NCCL_DEBUG=INFO

export MASTER_ADDR=`hostname -i | cut -d' ' -f1`
export MASTER_PORT=`comm -23 <(seq 49152 65535 | sort) <(ss -Htan | awk '{print $4}' | cut -d':' -f2 | sort -u) | shuf | head -n 1`
export WORLD_SIZE=$((SLURM_JOB_NUM_NODES * SLURM_GPUS_PER_NODE))

# for sequence parallelism
export CUDA_DEVICE_MAX_CONNECTIONS=1

export GPUS_PER_NODE=$SLURM_GPUS_PER_NODE
export NNODES=$SLURM_JOB_NUM_NODES

# Model conversion parameters (example values, modify as needed)
MODEL_SIZE=$1
LOAD_DIR=$2
USE_CUDA=${USE_CUDA:-"true"}
PR=${PR:-"bf16"}
HF_DIR=$3

if [ -z "${HF_DIR}" ]; then
    SAVE_DIR=$LOAD_DIR/core
else
    SAVE_DIR=$LOAD_DIR/hf
fi

ENROOT_IMAGE_PATH=/t1data/project/alignment/enroot_image
export MOUNT="/t1data:/t1data"

echo "MODEL_SIZE: $MODEL_SIZE"
echo "LOAD_DIR: $LOAD_DIR"
echo "SAVE_DIR: $SAVE_DIR"
echo "USE_CUDA: $USE_CUDA"
echo "PR: $PR"
echo "HF_DIR: $HF_DIR"
echo "ENROOT_IMAGE_PATH: $ENROOT_IMAGE_PATH"

OTHER_ARGS=()
if [ -n "${HF_DIR}" ] && [ -d "${HF_DIR}" ]; then
    OTHER_ARGS+=(
        --tokenizer-type HuggingFaceTokenizer
        --tokenizer-model ${HF_DIR}
        --hf-dir ${HF_DIR}
        --mcore2hf
    )
    mkdir -p ${SAVE_DIR}
    find -L ${HF_DIR} -maxdepth 1 -type f -name "*.json" -print0 | xargs -0 cp -t ${SAVE_DIR}
    # find -L ${HF_DIR} -maxdepth 1 -type f -name "merges.txt" -print0 | xargs -0 cp -t ${SAVE_DIR}
else
    OTHER_ARGS+=(
        --tokenizer-type HuggingFaceTokenizer
        --tokenizer-model ${LOAD_DIR}
    )
    mkdir -p ${SAVE_DIR}
    find -L ${LOAD_DIR} -maxdepth 1 -type f -name "*.json" -print0 | xargs -0 cp -t ${SAVE_DIR}
    # find -L ${LOAD_DIR} -maxdepth 1 -type f -name "merges.txt" -print0 | xargs -0 cp -t ${SAVE_DIR}
fi

if [ ${USE_CUDA} = true ]; then
    OTHER_ARGS+=(
        --use-gpu
    )
fi

if [ ${PR} = fp16 ]; then
    OTHER_ARGS+=(
        --fp16
    )
elif [ ${PR} = bf16 ]; then
    OTHER_ARGS+=(
        --bf16
    )
fi

GPT_MODEL_ARGS=(
    --normalization RMSNorm
    --swiglu
    --disable-bias-linear
    --seq-length 1
    --max-position-embeddings 8192
    --attention-backend flash # Can use (flash/fused/unfused/local)
    --position-embedding-type rope
    --kv-channels 128
    --qk-layernorm
    --group-query-attention
)

if [ $MODEL_SIZE = 0.6B ]; then
    GPT_MODEL_ARGS+=(
        --num-layers 28
        --hidden-size 1024
        --ffn-hidden-size 3072
        --num-attention-heads 16
        --num-query-groups 8
    )
    MODEL_PARALLEL_ARGS=(
        --tensor-model-parallel-size 1
        --pipeline-model-parallel-size 4
    )
elif [ $MODEL_SIZE = 1.7B ]; then
    GPT_MODEL_ARGS+=(
        --num-layers 28
        --hidden-size 2048
        --ffn-hidden-size 6144
        --num-attention-heads 16
        --num-query-groups 8
    )
    MODEL_PARALLEL_ARGS=(
        --tensor-model-parallel-size 1
        --pipeline-model-parallel-size 4
    )
elif [ $MODEL_SIZE = 4B ]; then
    GPT_MODEL_ARGS+=(
        --num-layers 36
        --hidden-size 2560
        --ffn-hidden-size 9728
        --num-attention-heads 32
        --num-query-groups 8
    )
    MODEL_PARALLEL_ARGS=(
        --tensor-model-parallel-size 2
        --pipeline-model-parallel-size 1
    )
elif [ $MODEL_SIZE = 8B ]; then
    GPT_MODEL_ARGS+=(
        --num-layers 36
        --hidden-size 4096
        --ffn-hidden-size 12288
        --num-attention-heads 32
        --untie-embeddings-and-output-weights
        --num-query-groups 8
    )
    MODEL_PARALLEL_ARGS=(
        --tensor-model-parallel-size 1
        --pipeline-model-parallel-size 4
    )
elif [ $MODEL_SIZE = 14B ]; then 
    GPT_MODEL_ARGS+=(
        --num-layers 40
        --hidden-size 5120
        --ffn-hidden-size 17408
        --num-attention-heads 40
        --untie-embeddings-and-output-weights
        --num-query-groups 8
    )
    MODEL_PARALLEL_ARGS=(
        --tensor-model-parallel-size 1
        --pipeline-model-parallel-size 8
    )
elif [ $MODEL_SIZE = 32B ]; then
    GPT_MODEL_ARGS+=(
        --num-layers 64
        --hidden-size 5120
        --ffn-hidden-size 25600
        --num-attention-heads 64
        --untie-embeddings-and-output-weights
        --num-query-groups 8
    )
    MODEL_PARALLEL_ARGS=(
        --tensor-model-parallel-size 1
        --pipeline-model-parallel-size 8
    )
elif [ $MODEL_SIZE = A3B ]; then
    GPT_MODEL_ARGS+=(
        --num-layers 48
        --hidden-size 2048
        --ffn-hidden-size 6144
        --moe-ffn-hidden-size 768
        --num-attention-heads 32
        --untie-embeddings-and-output-weights
        --moe-router-score-function softmax
        --moe-token-dispatcher-type alltoall
        --moe-router-topk 8
        --moe-layer-freq "'([1]*48)'"
        --num-experts 128
        --num-query-groups 4
    )
    MODEL_PARALLEL_ARGS=(
        --tensor-model-parallel-size 1
        --pipeline-model-parallel-size 1
        --expert-model-parallel-size 8
    )
elif [ $MODEL_SIZE = A22B ]; then
    echo "Please use 16xH20 for conversion"
    exit
fi

TRAINING_ARGS=(
    --micro-batch-size 1 
    --global-batch-size 1024
    --train-iters 500000 
    --weight-decay 0.1 
    --adam-beta1 0.9 
    --adam-beta2 0.95 
    --init-method-std 0.006 
    --clip-grad 1.0 
    --bf16
    --lr 6.0e-5 
    --lr-decay-style cosine 
    --min-lr 6.0e-6
    --lr-warmup-fraction .001 
    --lr-decay-iters 430000 
)

EVAL_AND_LOGGING_ARGS=(
    --log-interval 100
    --save-interval 10000 
    --eval-interval 1000 
    --eval-iters 10
)

CONVERT_ARGS=(
    --model-type GPT 
    --load-dir ${LOAD_DIR}
    --save-dir ${SAVE_DIR}
    
    # --padded-vocab-size 151936
    --no-load-optim
    --no-load-rng
    --logging-level 20
)

run_cmd="python ${CONVERTOR_DIR}/impl/convert.py \
     ${GPT_MODEL_ARGS[@]} \
     ${TRAINING_ARGS[@]} \
     ${MODEL_PARALLEL_ARGS[@]} \
     ${EVAL_AND_LOGGING_ARGS[@]} \
     ${CONVERT_ARGS[@]} \
     ${OTHER_ARGS[@]}"

echo MASTER_ADDR:$MASTER_ADDR
echo MASTER_PORT:$MASTER_PORT
echo WORLD_SIZE:$WORLD_SIZE
echo SLURM_NTASKS:$SLURM_NTASKS
echo container-image:"$ENROOT_IMAGE_PATH/megatron+25.04_te_pr.sqsh"
echo $run_cmd

srun -l \
    --mpi=pmix --exclusive \
    --container-image="$ENROOT_IMAGE_PATH/megatron+25.04_te_pr.sqsh" \
    --container-mounts="${MOUNT}" \
    --output=${MEGATRON_PATH}/logs/%j.%x.log \
     bash -c "$run_cmd"

echo "Conversion completed!"
