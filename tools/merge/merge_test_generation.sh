#!/bin/bash
#SBATCH --job-name=merge_test_generation
#SBATCH --nodes=1
#SBATCH --gpus-per-node=4
#SBATCH --ntasks-per-node=4
#SBATCH --output=logs/%j.%x.info.log
#SBATCH --error=logs/%j.%x.error.log

# iter
MODEL_SIZE=1B
iter=0095980
model_path=$PWD/checkpoints/gpt3_1B_0.1.6
LOG_PATH=$PWD/logs
ENROOT_IMAGE_PATH=$PWD/enroot_image

# generation
GPUS_PER_NODE=1
NNODES=1
WORLD_SIZE=$((GPUS_PER_NODE*NNODES))
MP_SIZE=1
PIPE_SIZE=1
MASTER_ADDR=localhost
MASTER_PORT=6000
NODE_RANK=0
TOK_MODEL=$PWD/tokenizer/kogpt2.5.0_tokenizer-51200.json
CHECKPOINT_PATH=${model_path}/pp_merged/merged/

if [ -f tools/merge/args_models.sh ]; then
    source tools/merge/args_models.sh
else
    echo "No model arguments files"
    exit 1
fi

NUM_LAYER=`eval "echo \$((LAYER_NUM_${MODEL_SIZE}))"`
HIDDEN_SIZE=`eval "echo \$((HIDDEN_SIZE_${MODEL_SIZE}))"`
NUM_ATTENTION_HEADS=`eval "echo \$((NUM_ATTENTION_HEADS_${MODEL_SIZE}))"`

echo "${MODEL_SIZE} NUM_LAYER: $NUM_LAYER"
echo "${MODEL_SIZE} HIDDEN_SIZE: $HIDDEN_SIZE"
echo "${MODEL_SIZE} NUM_ATTENTION_HEADS: $NUM_ATTENTION_HEADS"

options=" \
    --tensor-model-parallel-size $MP_SIZE \
    --tokenizer-type KoGPTTokenizer \
    --tokenizer-file $TOK_MODEL \
    --num-layers $NUM_LAYER\
    --hidden-size $HIDDEN_SIZE \
    --num-attention-heads $NUM_ATTENTION_HEADS \
    --seq-length 1024 \
    --out-seq-length 1024 \
    --max-position-embeddings 1024 \
    --micro-batch-size 1 \
    --load $CHECKPOINT_PATH \
    --DDP-impl torch \
    --pipeline-model-parallel-size 1 \
    --fp16 \
    --genfile $PWD/unconditional_samples.json \
    --num-samples 2 \
    --top_p 0.9 \
    --no-load-rng \
    --recompute"

run_cmd="WORLD_SIZE=$WORLD_SIZE \
    PYTHONPATH=$PWD python -u $PWD/tools/generate_samples_gpt.py $@ ${options} && cat $PWD/unconditional_samples.json"

echo $run_cmd

# bash -c "$run_cmd"

srun -l \
    --container-image="$ENROOT_IMAGE_PATH/megatron+21.05-py3.sqsh" \
    --container-mounts="/t2slurm:/t2slurm" \
    --output=$LOG_PATH/%j.merge.e$EPOCHS.log \
    sh -c "$run_cmd"
set +x
