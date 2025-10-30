#!/bin/bash
#SBATCH --job-name=qwen3-A22B_dpo.align
#SBATCH --partition=compute-gpu
#SBATCH --nodes=16
#SBATCH --gpus-per-node=8
#SBATCH --ntasks-per-node=8
#SBATCH --cpus-per-task=16
#SBATCH --output=logs/%j.%x.info.log
#SBATCH --error=logs/%j.%x.error.log
#SBATCH --time=30-0

source $PWD/slurm/common.sh

HOSTNAME=$(hostname)
if [[ "$HOSTNAME" == *"TITAN"* ]]; then
    echo "▶ Detected Titan host: $HOSTNAME"
    source "$PWD/slurm/platform/titan.sh"
elif [[ "$HOSTNAME" == *"LAMBDA"* ]]; then
    echo "▶ Detected Lambda host: $HOSTNAME"
    source "$PWD/slurm/platform/lambda.sh"
elif [[ "$HOSTNAME" == *"compute-gpu-st-distributed-ml"* ]]; then
    echo "▶ Detected AWS host: $HOSTNAME"
    source "$PWD/slurm/platform/aws.sh"
else
    echo "Unknown host: $HOSTNAME"
    exit 1
fi

export NCCL_DEBUG=WARN
# export NCCL_DEBUG=INFO
export TOKENIZERS_PARALLELISM=False
export NCCL_TIMEOUT=1800
# export TORCH_NCCL_TRACE_BUFFER_SIZE=100000
# export TORCH_DISTRIBUTED_DEBUG=DETAIL
##################
#export ARBITRARY_ATTN_MASK=True
##################
BASE_CHECKPOINT_PATH=/t1data/project/alignment/models2/A.X_4.5_A22B_SFT/mcore
CONFIG_PATH=$PWD/examples_post_training/pb_configs/sft.20250919_A.X_v4.5_if5x.json
ENROOT_IMAGE_PATH=/t1data/project/alignment/enroot_image
TRAIN_DATASET_PATH=$PWD/examples_post_training/dpo_configs/dpo.20251027_A.X_v4.5.csv
TOK_PATH=/t1data/project/alignment/tokenizer/bbpe_160K_250813

GBS=256

# 
LR=${LR:-6e-8}
MIN_LR=${MIN_LR:-6e-9}


# LR=6e-7
# MIN_LR=6e-8

SEQ_LEN=8192
RESPONSE_LEN=2048
ROPE_BASE=1000000
options=" \
    --prompt-builder-config-path $CONFIG_PATH \
    --epochs 2 \
    \
    --auto-detect-ckpt-format \
    --export-te-mcore-model \
    --eod-mask-loss \
    --finetune \
    --save-interval-ratio 0.125 \
    --enforce-eos \
    \
    --distributed-timeout-minutes 30 \
    --tensor-model-parallel-size 1 \
    --pipeline-model-parallel-size 8 \
    --decoder-first-pipeline-num-layers 5 \
    --decoder-last-pipeline-num-layers 5 \
    --context-parallel-size 1 \
    --expert-model-parallel-size 8 \
    --expert-tensor-parallel-size 1 \
    --use-distributed-optimizer \
    \
    --disable-bias-linear \
    --micro-batch-size 1 \
    --global-batch-size ${GBS} \
    --cross-entropy-loss-fusion \
    --recompute-granularity full \
    --recompute-method uniform \
    --recompute-num-layers 1 \
    \
    --seq-length $SEQ_LEN \
    --max-prompt-length $((SEQ_LEN - RESPONSE_LEN)) \
    --tokenizer-type HuggingFaceTokenizer \
    --tokenizer-model $TOK_PATH \
    --log-interval 10 \
    --log-memory-to-tensorboard \
    --record-memory-history \
    --eval-iters 10 \
    --eval-interval 100000 \
    --distributed-timeout-minutes 30 \
    --data-cache-path $IDX_PATH \
    --save $CHECKPOINT_PATH \
    --save-interval 5000 \
    --no-save-optim \
    --no-save-rng \
    --dataloader-type cyclic \
    \
    --num-layers 94 \
    --hidden-size 4096 \
    --ffn-hidden-size 12288 \
    --num-attention-heads 64 \
    --num-query-groups 4 \
    --group-query-attention \
    --kv-channels 128 \
    --max-position-embeddings $SEQ_LEN \
    --use-rotary-position-embeddings \
    --position-embedding-type rope \
    --rotary-base $ROPE_BASE \
    --normalization RMSNorm \
    --norm-epsilon 1e-6 \
    --swiglu \
    --untie-embeddings-and-output-weights \
    --load $BASE_CHECKPOINT_PATH \
    --no-load-optim \
    --no-load-rng \
    --clip-grad 1.0 \
    --weight-decay 0.01 \
    \
    --adam-beta1 0.9 \
    --adam-beta2 0.95 \
    --attention-dropout 0.0 \
    --hidden-dropout 0.0 \
    --lr-warmup-fraction 0.05 \
    --lr ${LR} \
    --min-lr ${MIN_LR} \
    --lr-decay-style linear \
    --init-method-std 0.01 \
    \
    --num-experts 128 \
    --moe-grouped-gemm \
    --moe-layer-freq '([1]*94)' \
    --moe-ffn-hidden-size 1536 \
    --moe-router-load-balancing-type aux_loss \
    --moe-router-pre-softmax \
    --moe-router-topk 8 \
    --moe-token-dispatcher-type alltoall \
    --moe-permute-fusion \
    --moe-router-pre-softmax \
    --moe-expert-capacity-factor 2.5 \
    --moe-aux-loss-coeff 0.0000001 \
    \
    --timing-log-level 2 \
    --no-one-logger \
    --no-mlflow \
    --tensorboard-dir $TENSORBOARD_PATH \
    --log-validation-ppl-to-tensorboard \
    --log-throughput \
    \
    --use-flash-attn \
    --qk-layernorm \
    --overlap-grad-reduce \
    --overlap-param-gather \
    --bf16 \
    \
    --dpo-mode simpo \
    --data-path $TRAIN_DATASET_PATH \
    --dpo-beta 2.0 \
    --simpo-gamma 1.5 \
    --dpo-sft-loss-coeff 0.2 \
    "
    #  \
    # --use-sequence-packing \
    # --reset-position-ids \
    # --reset-attention-mask \

run_cmd="$RUN_PREFIX cd $PWD; PWD=$PWD python -u ${PWD}/examples_post_training/dpo/finetune_w_sp.py ${options} $@"

echo MASTER_ADDR:$MASTER_ADDR
echo MASTER_PORT:$MASTER_PORT
echo WORLD_SIZE:$WORLD_SIZE
echo SLURM_NTASKS:$SLURM_NTASKS
echo $run_cmd

srun --unbuffered -l \
    --mpi=pmix --exclusive \
    --no-container-mount-home \
    --container-image="$ENROOT_IMAGE_PATH/megatron+25.04_te_pr.sqsh" \
    --container-mounts="${MOUNT}" \
    --output=$LOG_PATH/%j.%x.log \
    bash -c "$run_cmd"
set +x

TITLE="finished"
MSG="$SLURM_JOB_ID $SLURM_JOB_NAME has been finished"


chmod 775 $CHECKPOINT_PATH
