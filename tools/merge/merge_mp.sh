#!/bin/bash
#SBATCH --job-name=merge_mp
#SBATCH --nodes=1
#SBATCH --gpus-per-node=4
#SBATCH --ntasks-per-node=4
#SBATCH --output=logs/%j.%x.info.log
#SBATCH --error=logs/%j.%x.error.log


export MASTER_ADDR=$(hostname -i | cut -d' ' -f1)
export MASTER_PORT=$(comm -23 <(seq 49152 65535 | sort) <(ss -Htan | awk '{print $4}' | cut -d':' -f2 | sort -u) | shuf | head -n 1)
export WORLD_SIZE=$((SLURM_JOB_NUM_NODES * SLURM_GPUS_PER_NODE))
export NCCL_IB_GID_INDEX=3
export NCCL_IB_HCA=mlx5_0,mlx5_2,mlx5_6,mlx5_8,mlx5_10,mlx5_12,mlx5_14,mlx5_16
export NCCL_IB_SL=5

# # iter
iter=0095980
model_path=$PWD/checkpoints/gpt3_1B_0.1.6

# # k mp -> 1 mp
GPUS_PER_NODE=4
NNODES=1
WORLD_SIZE=($GPUS_PER_NODE*$NNODES)
MP_SIZE=4
PIPE_SIZE=1
MASTER_ADDR=localhost
MASTER_PORT=6000
NODE_RANK=0
TOK_MODEL=$PWD/tokenizer/kogpt2.5.0_tokenizer-51200.json
CHECKPOINT_PATH=${model_path}/pp_merged

options=" \
    --model-type GPT \
    --tensor-model-parallel-size $MP_SIZE \
    --tokenizer-type KoGPTTokenizer \
    --tokenizer-file $TOK_MODEL \
    --num-layers 24 \
    --hidden-size 1920 \
    --num-attention-heads 16 \
    --seq-length 1024 \
    --max-position-embeddings 1024 \
    --micro-batch-size 8 \
    --load $CHECKPOINT_PATH \
    --save $CHECKPOINT_PATH/merged \
    --DDP-impl torch \
    --pipeline-model-parallel-size 1 \
    --fp16"

run_cmd="WORLD_SIZE=$WORLD_SIZE \
    PYTHONPATH=$PWD python -u $PWD/tools/merge/merge_mp_partitions.py $@ ${options}"

echo $run_cmd

LOG_PATH=$PWD/logs
ENROOT_IMAGE_PATH=$PWD/enroot_image

srun -l \
    --container-image="$ENROOT_IMAGE_PATH/megatron+21.05-py3.sqsh" \
    --container-mounts="/t2slurm:/t2slurm" \
    --output=$LOG_PATH/%j.merge.e$EPOCHS.log \
    sh -c "$run_cmd"
set +x
