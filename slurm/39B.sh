#!/bin/bash
#SBATCH --job-name=39B-d230918
#SBATCH --nodes=80
#SBATCH --cpus-per-task=16
#SBATCH --gpus-per-node=8
#SBATCH --ntasks-per-node=8
#SBATCH --output=logs/%j.%x.info.log
#SBATCH --error=logs/%j.%x.error.log

source $PWD/slurm/common.sh
source $PWD/slurm/platform/titan.sh
source $PWD/slurm/dataset/2023.09.18.sh

export NCCL_DEBUG=WARN

options=" \
    --tensor-model-parallel-size 8 \
    --pipeline-model-parallel-size 2 \
    --num-layers 48 \
    --hidden-size 8192 \
    --num-attention-heads 64 \
    --seq-length 4096 \
    --max-position-embeddings 4096 \
    --position-embedding-type rope \
    --micro-batch-size 1 \
    --global-batch-size 960 \
    --rampup-batch-size 40 40 $RAMPUP_SAMPLES \
    --train-samples $TRAIN_SAMPLES \
    --lr-decay-samples $LR_DECAY_SAMPLES \
    --lr-warmup-fraction 0.01 \
    --lr 9.0e-5 \
    --min-lr 9.0e-6 \
    --lr-decay-style cosine \
    --log-interval 10 \
    --eval-iters 10 \
    --eval-interval 1000 \
    --ppl-eval-interval 10000 \
    --data-impl mmap \
    --reset-attention-mask \
    --reset-position-ids \
    --data-path $TRAIN_DATASET_PATH \
    --ppl-data-path $PPL_DATASET_PATH \
    --tokenizer-type HFTokenizer \
    --vocab-file $TOK_PATH \
    --data-cache-path $IDX_PATH \
    --load $CHECKPOINT_PATH \
    --save $CHECKPOINT_PATH \
    --save-interval 1000 \
    --save-settings-path $CHECKPOINT_PATH/settings.json \
    --split 990,8,2 \
    --clip-grad 1.0 \
    --weight-decay 0.1 \
    --adam-beta2 0.95 \
    --init-method-std 0.007 \
    --tensorboard-dir $TENSORBOARD_PATH \
    --log-validation-ppl-to-tensorboard \
    --bf16 \
    --DDP-impl local \
    --sequence-parallel \
    --recompute-activations \
    --use-distributed-optimizer \
    --use-flash-attn \
    --disable-bias-linear \
    --no-query-key-layer-scaling \
    --normalization RMSNorm \
    --swiglu \
    --untie-embeddings-and-output-weights \
    --group-query-attention \
    --num-query-groups 8 \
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
