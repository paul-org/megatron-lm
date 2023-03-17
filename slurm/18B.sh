#!/bin/bash
#SBATCH --job-name=18B-2022.7.29
#SBATCH --nodes=32
#SBATCH --cpus-per-task=16
#SBATCH --gpus-per-node=8
#SBATCH --ntasks-per-node=8
#SBATCH --output=logs/%j.%x.info.log
#SBATCH --error=logs/%j.%x.error.log

source $PWD/slurm/common.sh
source $PWD/slurm/platform/titan.sh
source $PWD/slurm/dataset/2022.12.15.sh

export NCCL_DEBUG=INFO

options=" \
    --tensor-model-parallel-size 8 \
    --pipeline-model-parallel-size 1 \
    --num-layers 40 \
    --hidden-size 6144 \
    --num-attention-heads 48 \
    --seq-length 1024 \
    --max-position-embeddings 1024 \
    --pos-embed alibi \
    --micro-batch-size 2 \
    --global-batch-size 2048 \
    --rampup-batch-size 64 64 $RAMPUP_SAMPLES \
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
    --eod-mask-loss \
    --reset-attention-mask \
    --reset-position-ids \
    --data-path $TRAIN_DATASET_PATH \
    --tokenizer-type KoGPTTokenizer \
    --vocab-file $TOK_PATH \
	--idx-path $IDX_PATH \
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
    --fp16 \
    --sequence-parallel \
    --DDP-impl torch \
    --recompute-activations \
    --num-workers 1 \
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
