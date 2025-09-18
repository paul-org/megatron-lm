#!/bin/bash
#SBATCH --job-name=qwen3-A3B_sft.align
#SBATCH --partition=batch
#SBATCH --nodes=16
#SBATCH --gpus-per-node=8
#SBATCH --ntasks-per-node=8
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
else
    echo "❌ Unknown host: $HOSTNAME"
    exit 1
fi
export NCCL_DEBUG=WARN
export TOKENIZERS_PARALLELISM=False
BASE_CHECKPOINT_PATH=/t1data/users/ethan/Megatron-LM/checkpoints/523271.qwen3-A22B.long
CONFIG_PATH=$PWD/examples_post_training/pb_configs/sft.20250715_A.X_v4.0.json
ENROOT_IMAGE_PATH=/t1data/project/container/enroot

SEQ_LEN=4096
ROPE_BASE=1000000
options=" \
    --prompt-builder-config-path $CONFIG_PATH \
    --epochs 3 \
    \
    --auto-detect-ckpt-format \
    --export-te-mcore-model \
    --eod-mask-loss \
    --finetune \
    --save-interval-ratio 1.0 \
    --reset-position-ids \
    --reset-attention-mask \
    --dataloader-type cyclic \
    --use-sequence-packing \
    \
    --distributed-timeout-minutes 30 \
    --tensor-model-parallel-size 1 \
    --pipeline-model-parallel-size 16 \
    --decoder-first-pipeline-num-layers 5 \
    --decoder-last-pipeline-num-layers 5 \
    --context-parallel-size 1 \
    --expert-model-parallel-size 8 \
    --expert-tensor-parallel-size 1 \
    --use-distributed-optimizer \
    \
    --use-flash-attn \
    --disable-bias-linear \
    --micro-batch-size 1 \
    --global-batch-size 512 \
    --cross-entropy-loss-fusion \
    --cross-entropy-fusion-impl te \
    --recompute-granularity full \
    --recompute-method uniform \
    --recompute-num-layers 1 \
    \
    --seq-length $SEQ_LEN \
    --tokenizer-type HuggingFaceTokenizer \
    --tokenizer-model $TOK_PATH \
    --reset-position-ids \
    --reset-attention-mask \
    --log-interval 10 \
    --eval-iters 10 \
    --eval-interval 100000 \
    --distributed-timeout-minutes 30 \
    --data-path $TRAIN_DATASET_PATH \
    --data-cache-path $IDX_PATH \
    --save $CHECKPOINT_PATH \
    --save-interval 5000 \
    --dataloader-type cyclic \
    \
    --num-layers 94 \
    --hidden-size 4096 \
    --ffn-hidden-size 12288 \
    --num-attention-heads 64 \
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
    --save $CHECKPOINT_PATH \
    --save-interval 150 \
    --clip-grad 1.0 \
    --weight-decay 0.1 \
    --adam-beta2 0.95 \
    \
    --attention-dropout 0.0 \
    --hidden-dropout 0.0 \
    --lr-warmup-fraction 0.05 \
    --lr 3e-5 \
    --min-lr 3e-6 \
    --lr-decay-style linear \
    --adam-beta2 0.95 \
    \
    --num-experts 128 \
    --moe-grouped-gemm \
    --moe-layer-freq '([1]*94)' \
    --moe-ffn-hidden-size 1536 \
    --moe-router-load-balancing-type aux_loss \
    --moe-router-score-function softmax \
    --moe-router-topk 8 \
    --moe-token-dispatcher-type alltoall \
    --moe-permute-fusion \
    --moe-router-pre-softmax \
    --moe-aux-loss-coeff 1e-3 \
    \
    --log-interval 1 \
    --log-throughput \
    --eval-iters 1 \
    --init-method-std 0.01 \
    --bf16 \
    --group-query-attention \
    --num-query-groups 4 \
    --tensorboard-dir $TENSORBOARD_PATH \
    --qk-layernorm \
    --overlap-grad-reduce \
    --overlap-param-gather \
    --no-load-optim \
    --no-load-rng \
    --moe-expert-capacity-factor 2.5 \
    "

run_cmd="$RUN_PREFIX cd $PWD; PWD=$PWD python -u ${PWD}/examples_post_training/sft/finetune_w_sp.py ${options} $@"

echo MASTER_ADDR:$MASTER_ADDR
echo MASTER_PORT:$MASTER_PORT
echo WORLD_SIZE:$WORLD_SIZE
echo SLURM_NTASKS:$SLURM_NTASKS
echo $run_cmd

srun -l \
    --mpi=pmix --exclusive \
    --no-container-mount-home \
    --container-image="$ENROOT_IMAGE_PATH/megatron+25.04_te_pr.sqsh" \
    --container-mounts="${MOUNT}" \
    --output=$LOG_PATH/%j.%x.log \
    bash -c "$run_cmd"
set +x

TITLE="finished"
MSG="$SLURM_JOB_ID $SLURM_JOB_NAME has been finished"


# 523035 / 512 global batch