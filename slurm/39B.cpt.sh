#!/bin/bash
#SBATCH --job-name=gptL_39B_d240207_16k_mix_continual_240207_100B_smaller_lr
#SBATCH --nodes=64
#SBATCH --cpus-per-task=16
#SBATCH --gpus-per-node=8
#SBATCH --ntasks-per-node=8
#SBATCH --output=logs/%j.%x.info.log
#SBATCH --error=logs/%j.%x.error.log

source $PWD/slurm/common.sh
source $PWD/slurm/platform/titan.sh
source $PWD/slurm/dataset/2024.02.07.over.4k_mix.sh

export NCCL_DEBUG=WARN
BASE_CHECKPOINT_PATH=/t1data/project/checkpoints/gptL_39B_d240207
SEQ_LEN=16384
ROPE_BASE=500000
options=" \
    --tensor-model-parallel-size 8 \
    --pipeline-model-parallel-size 2 \
    --num-layers 48 \
    --hidden-size 8192 \
    --num-attention-heads 64 \
    --seq-length $SEQ_LEN \
    --max-position-embeddings $SEQ_LEN \
    --max-tokens-to-oom $SEQ_LEN \
    --position-embedding-type rope \
    --rotary-base $ROPE_BASE \
    --micro-batch-size 1 \
    --global-batch-size 320 \
    --train-samples $TRAIN_SAMPLES \
    --lr-decay-samples $LR_DECAY_SAMPLES \
    --lr-warmup-fraction 0.01 \
    --lr 1.0e-5 \
    --min-lr 1.0e-6 \
    --lr-decay-style cosine \
    --log-interval 10 \
    --eval-iters 10 \
    --eval-interval 100 \
    --reset-attention-mask \
    --reset-position-ids \
    --data-path $TRAIN_DATASET_PATH \
    --renormalize-blend-weights \
    --tokenizer-type HuggingFaceTokenizer \
    --tokenizer-model $TOK_PATH \
    --data-cache-path $IDX_PATH \
    --save-interval 5000 \
    --save $CHECKPOINT_PATH \
    --config-logger-dir $CHECKPOINT_PATH \
    --load $BASE_CHECKPOINT_PATH \
    --no-load-optim \
    --split 990,8,2 \
    --clip-grad 1.0 \
    --weight-decay 0.1 \
    --adam-beta2 0.95 \
    --init-method-std 0.007 \
    --tensorboard-dir $TENSORBOARD_PATH \
    --log-validation-ppl-to-tensorboard \
    --bf16 \
    --sequence-parallel \
    --recompute-activations \
    --use-distributed-optimizer \
    --use-flash-attn \
    --disable-bias-linear \
    --normalization RMSNorm \
    --swiglu \
    --untie-embeddings-and-output-weights \
    --group-query-attention \
    --num-query-groups 8 \
    --continual-pretraining \
    "

run_cmd="$RUN_PREFIX PWD=$PWD python -u ${PWD}/pretrain_gpt.py ${options} $@"

echo MASTER_ADDR:$MASTER_ADDR
echo MASTER_PORT:$MASTER_PORT
echo WORLD_SIZE:$WORLD_SIZE
echo SLURM_NTASKS:$SLURM_NTASKS
echo $run_cmd

srun -l \
    --mpi=pmix --exclusive \
    --no-container-mount-home \
    --container-image="$ENROOT_IMAGE_PATH/megatron+23.08.sqsh" \
    --container-mounts="${MOUNT}" \
    --output=$LOG_PATH/%j.%x.log \
    bash -c "$run_cmd"
set +x
