#!/bin/bash
#SBATCH --job-name=1.3B-d231125-16k-mix-500000-continual
#SBATCH --nodes=8
#SBATCH --cpus-per-task=16
#SBATCH --gpus-per-node=8
#SBATCH --ntasks-per-node=8
#SBATCH --output=logs/%j.%x.info.log
#SBATCH --error=logs/%j.%x.error.log

source $PWD/slurm/common.sh
source $PWD/slurm/platform/titan.sh
source $PWD/slurm/dataset/2023.11.25.long.mix.sh

export NCCL_DEBUG=WARN
# --rampup-batch-size 1024 1024 $RAMPUP_SAMPLES \
BASE_CHECKPOINT_PATH=/t1data/users/luke/Megatron-LM/checkpoints/gpt3_1B_d231125
SEQ_LEN=16384
# ROPE_BASE=10000 #500000
ROPE_BASE=500000
options=" \
    --tensor-model-parallel-size 1 \
    --pipeline-model-parallel-size 1 \
    --num-layers 24 \
    --hidden-size 2048 \
    --num-attention-heads 16 \
    --seq-length $SEQ_LEN \
    --max-position-embeddings $SEQ_LEN \
    --max-tokens-to-oom $SEQ_LEN \
    --position-embedding-type rope \
    --rotary-base $ROPE_BASE \
    --micro-batch-size 1 \
    --global-batch-size 256 \
    --train-samples $TRAIN_SAMPLES \
    --lr-decay-samples $LR_DECAY_SAMPLES \
    --lr-warmup-fraction 0.01 \
    --lr 2.0e-5 \
    --min-lr 2.0e-6 \
    --lr-decay-style cosine \
    --log-interval 10 \
    --eval-iters 10 \
    --eval-interval 1000 \
    --reset-attention-mask \
    --reset-position-ids \
    --data-path $TRAIN_DATASET_PATH \
    --tokenizer-type HFTokenizer \
    --vocab-file $TOK_PATH \
    --data-cache-path $IDX_PATH \
    --save-interval 1000 \
    --save $CHECKPOINT_PATH \
    --save-settings-path $CHECKPOINT_PATH/settings.json \
    --load $BASE_CHECKPOINT_PATH \
    --no-load-optim \
    --split 949,50,1 \
    --clip-grad 1.0 \
    --weight-decay 0.1 \
    --adam-beta2 0.95 \
    --init-method-std 0.014 \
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
