#!/bin/bash
#SBATCH --job-name=qwen3-A3B_sft.align
#SBATCH --partition=batch
#SBATCH --nodes=2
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
    echo "Unknown host: $HOSTNAME"
    exit 1
fi

export NCCL_DEBUG=WARN
export TOKENIZERS_PARALLELISM=False
BASE_CHECKPOINT_PATH=/sas_data/models/A.X/A.X_4.5_base_A3B_r250915/core/
CONFIG_PATH=$PWD/examples/post_training/pb_configs/sft.20250715_A.X_v4.0.json
CONFIG_PATH=$PWD/test_pb.json
ENROOT_IMAGE_PATH=/t1data/project/container/enroot

SEQ_LEN=4096
ROPE_BASE=1000000
options=" \
    --prompt-builder-config-path $CONFIG_PATH \
    --epochs 50 \
    \
    --auto-detect-ckpt-format \
    --export-te-mcore-model \
    --eod-mask-loss \
    --finetune \
    --save-interval-ratio 1000.0 \
    --use-sequence-packing \
    \
    --tensor-model-parallel-size 1 \
    --pipeline-model-parallel-size 2 \
    --context-parallel-size 1 \
    --expert-model-parallel-size 8 \
    --expert-tensor-parallel-size 1 \
    --use-distributed-optimizer \
    \
    --use-flash-attn \
    --disable-bias-linear \
    --micro-batch-size 1 \
    --global-batch-size 64 \
    --cross-entropy-loss-fusion \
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
    --num-layers 48 \
    --hidden-size 2048 \
    --ffn-hidden-size 6144 \
    --num-attention-heads 32 \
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
    --norm-epsilon 1e-6 \
    --adam-beta1 0.9 \
    --attention-dropout 0.0 \
    --hidden-dropout 0.0 \
    --lr-warmup-fraction 0.05 \
    --lr 6e-06 \
    --min-lr 1e-06 \
    --lr-decay-style linear \
    --adam-beta2 0.95 \
    --init-method-std 0.01 \
    \
    --num-experts 128 \
    --moe-grouped-gemm \
    --moe-layer-freq '([1]*48)' \
    --moe-ffn-hidden-size 768 \
    --moe-router-load-balancing-type aux_loss \
    --moe-router-pre-softmax \
    --moe-router-topk 8 \
    --moe-token-dispatcher-type alltoall \
    --moe-permute-fusion \
    --moe-router-pre-softmax \
    --moe-aux-loss-coeff 1e-3 \
    \
    --timing-log-level 2 \
    --no-one-logger \
    --tensorboard-dir $TENSORBOARD_PATH \
    --log-validation-ppl-to-tensorboard \
    --log-throughput \
    \
    --recompute-activations \
    --use-flash-attn \
    --normalization RMSNorm \
    --qk-layernorm \
    --swiglu \
    --untie-embeddings-and-output-weights \
    --no-load-optim \
    --no-load-rng \
    --overlap-grad-reduce \
    --overlap-param-gather \
    --bf16 \
    --continual-pretraining \
    --freeze-decoder \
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


# 523035 / 512 global batch \ --lr-warmup-fraction 0.05 \  --lr 6e-06 \ --min-lr 1e-06 \ moe-aux-loss-coeff 1e-3
# 523138 / 64 global batch
# 523189 / 64 global batch / reverse attention mask / 오류 (base 모델 잘못됨)

# 523357
