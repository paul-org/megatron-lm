#!/bin/bash
#SBATCH --job-name=qwen3-A3B_sft
#SBATCH --partition=batch
#SBATCH --nodes=4
#SBATCH --cpus-per-task=16
#SBATCH --gpus-per-node=8
#SBATCH --ntasks-per-node=8
#SBATCH --output=logs/%j.%x.info.log
#SBATCH --error=logs/%j.%x.error.log
#SBATCH --exclude=MDP-TITAN-GPU058
#SBATCH --time=30-0


source $PWD/slurm/common.sh
source $PWD/slurm/platform/titan.sh

export NCCL_DEBUG=WARN
BASE_CHECKPOINT_PATH=/sas_data/models/A.X/A.X_4.5_base_A3B_r250915/core/
CONFIG_PATH=$pwd/examples/post_training/configs/pb_configs/sft.20250715_A.X_v4.0.json

TRAIN_SAMPLES=128000

LR_DECAY_SAMPLES=$((TRAIN_SAMPLES * 80 / 100))
SEQ_LEN=4096
ROPE_BASE=1000000
options=" \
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
    --global-batch-size 128 \
    --cross-entropy-loss-fusion \
    \
    --seq-length $SEQ_LEN \
    --tokenizer-type HuggingFaceTokenizer \
    --tokenizer-model $TOK_PATH \
    --split 990,8,2 \
    --reset-position-ids \
    --log-interval 10 \
    --eval-iters 10 \
    --eval-interval 1000 \
    --no-create-attention-mask-in-dataloader \
    --num-dataset-builder-threads 16 \
    --distributed-timeout-minutes 30 \
    --data-path $TRAIN_DATASET_PATH \
    --data-cache-path $IDX_PATH \
    --save $CHECKPOINT_PATH \
    --save-interval 5000 \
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
    --weight-decay 0.1 \
    \
    --norm-epsilon 1e-6 \
    --adam-beta1 0.9 \
    --attention-dropout 0.0 \
    --hidden-dropout 0.0 \
    --lr-warmup-fraction 0.01 \
    --lr 3e-4 \
    --min-lr 3e-5 \
    --lr-decay-style cosine \
    --lr-decay-samples $LR_DECAY_SAMPLES \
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
    --use-distributed-optimizer \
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
    --freeze-decoder \
    \
    --prompt-builder-config-path $CONFIG_PATH \
    --auto-detect-ckpt-format \
    --export-te-mcore-model \
    --finetune \
    --finetune-hf-dataset /t1data/project/alignment/dataset/nvidia/Daring-Anteater/train.jsonl \
    --no-gradient-accumulation-fusion \
    --reset-attention-mask \
    --eod-mask-loss \
    --no-check-for-nan-in-loss-and-grad \
    --train-samples $TRAIN_SAMPLES \
    "

run_cmd="unset http_proxy; unset https_proxy; \
pip install --no-cache-dir --no-build-isolation --no-deps \
    --trusted-host pypi.org \
    --trusted-host pypi.python.org \
    --trusted-host files.pythonhosted.org \
    -r ${PWD}/examples/post_training/dryrun_test/requirements.txt && \
$RUN_PREFIX PWD=$PWD python -u ${PWD}/examples_post_training/dryrun_test/finetune.py ${options} $@"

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

