#!/bin/bash
#SBATCH --job-name=18B
#SBATCH --nodes=64
#SBATCH --cpus-per-task=16
#SBATCH --gpus-per-node=8
#SBATCH --ntasks-per-node=8
#SBATCH --output=logs/%j.%x.info.log
#SBATCH --error=logs/%j.%x.error.log

source $PWD/slurm/common.sh
source $PWD/slurm/platform/titan.sh
source $PWD/slurm/dataset/2022.12.15.sh

export NCCL_DEBUG=WARN

options=" \
    --tensor-model-parallel-size 8 \
    --pipeline-model-parallel-size 1 \
    --num-layers 40 \
    --hidden-size 6144 \
    --num-attention-heads 48 \
    --seq-length 2048 \
    --max-position-embeddings 2048 \
    --position-embedding-type learned_absolute \
    --micro-batch-size 2 \
    --global-batch-size 2048 \
    --rampup-batch-size 128 128 $RAMPUP_SAMPLES \
    --train-samples $TRAIN_SAMPLES \
    --lr-decay-samples $LR_DECAY_SAMPLES \
    --lr-warmup-fraction 0.01 \
    --lr 1.0e-4 \
    --min-lr 1.0e-5 \
    --lr-decay-style cosine \
    --log-interval 10 \
    --eval-iters 10 \
    --eval-interval 1000 \
    --data-impl mmap \
    --reset-attention-mask \
    --reset-position-ids \
    --data-path $TRAIN_DATASET_PATH \
    --tokenizer-type HFTokenizer \
    --vocab-file $TOK_PATH \
	--data-cache-path $IDX_PATH \
    --save-interval 1000 \
    --save $CHECKPOINT_PATH \
    --save-settings-path $CHECKPOINT_PATH/settings.json \
    --load $CHECKPOINT_PATH \
    --split 949,50,1 \
    --clip-grad 0.3 \
    --weight-decay 0.1 \
	--adam-beta2 0.95 \
	--init-method-std 0.006 \
    --tensorboard-dir $TENSORBOARD_PATH \
    --log-validation-ppl-to-tensorboard \
    --fp16 \
    --DDP-impl local \
    --sequence-parallel \
    --recompute-activations \
    --use-distributed-optimizer \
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
    --container-image="$ENROOT_IMAGE_PATH/megatron+22.11.sqsh" \
    --container-mounts="${MOUNT}" \
    --output=$LOG_PATH/%j.%x.log \
    bash -c "$run_cmd"
set +x
