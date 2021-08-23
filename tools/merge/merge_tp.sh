#!/bin/bash
#SBATCH --job-name=merge_tp
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --ntasks-per-node=1
#SBATCH --output=logs/%j.%x.info.log
#SBATCH --error=logs/%j.%x.error.log

# # k mp -> 1 mp
if [ $# -eq 0 ]; then
    MODEL_SIZE=125M
    POST_FIX=0.1.6
else
    MODEL_SIZE=$1
    POST_FIX=$2
fi
MODEL_PATH=$PWD/checkpoints/gpt3_${MODEL_SIZE}_${POST_FIX}
TOK_MODEL=$PWD/tokenizer/kogpt2.5.0_tokenizer-51200.json
CHECKPOINT_PATH=${MODEL_PATH}/pp_merged

export MASTER_ADDR=$(hostname -i | cut -d' ' -f1)
export MASTER_PORT=$(comm -23 <(seq 49152 65535 | sort) <(ss -Htan | awk '{print $4}' | cut -d':' -f2 | sort -u) | shuf | head -n 1)
export WORLD_SIZE=$((SLURM_JOB_NUM_NODES * SLURM_GPUS_PER_NODE))
export NCCL_IB_GID_INDEX=3
export NCCL_IB_HCA=mlx5_0,mlx5_2,mlx5_6,mlx5_8,mlx5_10,mlx5_12,mlx5_14,mlx5_16
export NCCL_IB_SL=5

# Fixed arguments
GPUS_PER_NODE=1
NNODES=1
WORLD_SIZE=($GPUS_PER_NODE*$NNODES)
MASTER_ADDR=localhost
MASTER_PORT=6000
NODE_RANK=0

if [ -f tools/merge/args_models.sh ]; then
    source tools/merge/args_models.sh
else
    echo "No model arguments files"
    exit 1
fi

NUM_LAYER=$(eval "echo $((LAYER_NUM_${MODEL_SIZE}))")
HIDDEN_SIZE=$(eval "echo $((HIDDEN_SIZE_${MODEL_SIZE}))")
NUM_ATTENTION_HEADS=$(eval "echo $((NUM_ATTENTION_HEADS_${MODEL_SIZE}))")
# TP_SIZE=$(eval "echo $((TP_SIZE_${MODEL_SIZE}))")
# PP_SIZE=$(eval "echo $((PP_SIZE_${MODEL_SIZE}))")

TOTAL_SIZE=$(find ${MODEL_PATH}/iter_*/*/model_optim_rng.pt | wc -l)
PP_SIZE=$(find ${MODEL_PATH}/iter_*/*/model_optim_rng.pt | grep mp_rank_00 | wc -l)
TP_SIZE=$((TOTAL_SIZE/PP_SIZE))

echo "${MODEL_SIZE} NUM_LAYER: $NUM_LAYER"
echo "${MODEL_SIZE} HIDDEN_SIZE: $HIDDEN_SIZE"
echo "${MODEL_SIZE} NUM_ATTENTION_HEADS: $NUM_ATTENTION_HEADS"
echo "${MODEL_SIZE} TP_SIZE: $TP_SIZE"

for value in [ $MODEL_SIZE $NUM_LAYER $HIDDEN_SIZE $NUM_ATTENTION_HEADS $TP_SIZE ];
do
    if [ -z $value ] || [ $value == 0 ]; then
        echo "Model arguement(${MODEL_SIZE}) should be checked"
        exit 1
    fi
done

options=" \
    --model-type GPT \
    --tensor-model-parallel-size $TP_SIZE \
    --tokenizer-type KoGPTTokenizer \
    --tokenizer-file $TOK_MODEL \
    --num-layers $NUM_LAYER \
    --hidden-size $HIDDEN_SIZE \
    --num-attention-heads $NUM_ATTENTION_HEADS \
    --seq-length 1024 \
    --max-position-embeddings 1024 \
    --micro-batch-size 8 \
    --load $CHECKPOINT_PATH \
    --save $CHECKPOINT_PATH/merged \
    --DDP-impl torch \
    --target-pipeline-model-parallel-size 1 \
    --fp16"

run_cmd="WORLD_SIZE=$WORLD_SIZE \
    PYTHONPATH=$PWD python -u $PWD/tools/merge/merge_tp_partitions.py ${options}"

echo $run_cmd

LOG_PATH=$PWD/logs
ENROOT_IMAGE_PATH=$PWD/enroot_image

# bash -c "$run_cmd"

if command -v srun &> /dev/null; then
    srun -l \
        --container-image="$ENROOT_IMAGE_PATH/megatron+21.05-py3.sqsh" \
        --container-mounts="/t2slurm:/t2slurm" \
        --output=$LOG_PATH/%j.merge.e$EPOCHS.log \
        sh -c "$run_cmd"            
else
    bash -c "$run_cmd"
fi
set +x
