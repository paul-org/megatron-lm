#!/bin/bash
#SBATCH --job-name=deepseek_convertor
#SBATCH --nodes=32
#SBATCH --partition=batch
#SBATCH --cpus-per-task=16
#SBATCH --gpus-per-node=8
#SBATCH --ntasks-per-node=8
#SBATCH --exclude=MDP-TITAN-GPU058,MDP-TITAN-GPU020,MDP-TITAN-GPU132
#SBATCH --output=/t1data/users/ethan/dev/Pai-Megatron-Patch/logs/%j.%x.info.log
#SBATCH --error=/t1data/users/ethan/dev/Pai-Megatron-Patch/logs/%j.%x.error.log

set -e
CURRENT_DIR=$PWD
CONVERTOR_DIR=$( dirname $( dirname ${CURRENT_DIR}))
MEGATRON_PATH=$( dirname $( dirname ${CONVERTOR_DIR}))

export MOUNT="/t1data:/t1data,/sas_data:/sas_data,/tmp/enroot-data/user-$UID:/tmp"

export PYTHONPATH=${CONVERTOR_DIR}/impl:${MEGATRON_PATH}:${MEGATRON_PATH}/Megatron-LM-250328:$PYTHONPATH
export CUDA_DEVICE_MAX_CONNECTIONS=1
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=true # for PyTorch >= 2.6

# Slurm 환경 변수 활용
NUM_NODES=${SLURM_JOB_NUM_NODES}
NODE_RANK=${SLURM_NODEID}
GPUS_PER_NODE=${SLURM_NTASKS_PER_NODE}
export UCX_TLS=rc
export NCCL_IB_ADAPTIVE_ROUTING=1
export NCCL_IB_SL=1
export NCCL_IGNORE_CPU_AFFINITY=1
export NCCL_SOCKET_IFNAME=bond0
export NCCL_MIN_NCHANNELS=1
export NCCL_BUFFSIZE=4194304
# export NCCL_DEBUG=INFO

export MASTER_ADDR=`hostname -i | cut -d' ' -f1`
export MASTER_PORT=`comm -23 <(seq 49152 65535 | sort) <(ss -Htan | awk '{print $4}' | cut -d':' -f2 | sort -u) | shuf | head -n 1`
export WORLD_SIZE=$((SLURM_JOB_NUM_NODES * SLURM_GPUS_PER_NODE))

# for sequence parallelism
export CUDA_DEVICE_MAX_CONNECTIONS=1

export GPUS_PER_NODE=$SLURM_GPUS_PER_NODE
export NNODES=$SLURM_JOB_NUM_NODES

MODEL_SIZE=$1 # NOTE: not used
LOAD_DIR=$2
SAVE_DIR=$3
MG2HF=$4
USE_CUDA=$5
PR=$6
HF_DIR=$7

OTHER_ARGS=()
if [ ${MG2HF} = true ]; then
    OTHER_ARGS+=(
        --tokenizer-type HuggingFaceTokenizer
        --tokenizer-model ${HF_DIR}
        --hf-dir ${HF_DIR}
        --mcore2hf
    )
else
    OTHER_ARGS+=(
        --tokenizer-type HuggingFaceTokenizer
        --tokenizer-model ${LOAD_DIR}
    )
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
    --num-layers 61
    --hidden-size 7168
    --ffn-hidden-size 18432
    --moe-ffn-hidden-size 2048
    --normalization RMSNorm
    --swiglu
    --disable-bias-linear
    --num-attention-heads 128

    --seq-length 1
    --max-position-embeddings 163840
    --attention-backend auto # Can use (flash/fused/unfused/local)
    --position-embedding-type rope

    --untie-embeddings-and-output-weights

    --moe-router-score-function sigmoid
    --moe-token-dispatcher-type alltoall
    --moe-router-topk 2
    --moe-router-group-topk 4
    --moe-router-num-groups 8
    --moe-router-enable-expert-bias
    --moe-layer-freq "'([0]*3+[1]*58)'"
    --moe-shared-expert-intermediate-size 2048 
    --num-experts 256
    --q-lora-rank 1536 
    --kv-lora-rank 512 
    --v-head-dim 128 
    --multi-latent-attention
    --no-rope-fusion
    --qk-layernorm
    --mtp-num-layers 1 
)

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

MODEL_PARALLEL_ARGS=(
    --tensor-model-parallel-size 1
    --pipeline-model-parallel-size 8
    --expert-model-parallel-size 4
    --decoder-first-pipeline-num-layers 7
    --decoder-last-pipeline-num-layers 6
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
    
    --padded-vocab-size 129280
    --no-load-optim
    --no-load-rng
    --synchronizer deepseek_v3

    --logging-level 20
)

run_cmd="python /t1data/users/ethan/dev/Pai-Megatron-Patch/toolkits/distributed_checkpoints_convertor/impl/convert.py \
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
echo $run_cmd

srun -l \
    --mpi=pmix --exclusive \
    --no-container-mount-home \
    --container-image="/t1data/project/container/enroot/dsw-registry.cn-wulanchabu.cr.aliyuncs.com+pai+pai-megatron-patch+25.02.sqsh" \
    --container-mounts="${MOUNT}" \
    --output=${MEGATRON_PATH}/logs/%j.%x.log \
     bash -c "$run_cmd"

echo "Conversion completed!"