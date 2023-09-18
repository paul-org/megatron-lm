#!/bin/bash
#SBATCH --job-name=merge_tp
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --ntasks-per-node=1
#SBATCH --output=logs/%j.%x.info.log
#SBATCH --error=logs/%j.%x.error.log

export CUDA_DEVICE_MAX_CONNECTIONS=1

# k mp -> 1 mp
if [ $# -eq 0 ]; then
    MODEL_SIZE=125M
    POST_FIX=0.1.6
else
    MODEL_SIZE=$1
    POST_FIX=$2
fi
MODEL_PATH=$PWD/checkpoints/gpt3_${MODEL_SIZE}_${POST_FIX}
TOK_MODEL=$(cat $MODEL_PATH/settings.json | jq '.vocab_file' | tr -d '"')
if [ -d ${MODEL_PATH}/pp_merged ]; then
    CHECKPOINT_PATH=${MODEL_PATH}/pp_merged
else
    CHECKPOINT_PATH=${MODEL_PATH}
fi

# copy settings.json
mkdir -p $MODEL_PATH/merged
cp $MODEL_PATH/settings.json $MODEL_PATH/merged/

if [ -f tools/merge/args_models.sh ]; then
    source tools/merge/args_models.sh
else
    echo "No model arguments files"
    exit 1
fi

NUM_LAYER=$(eval "echo $((LAYER_NUM_${MODEL_SIZE}))")
HIDDEN_SIZE=$(eval "echo $((HIDDEN_SIZE_${MODEL_SIZE}))")
NUM_ATTENTION_HEADS=$(eval "echo $((NUM_ATTENTION_HEADS_${MODEL_SIZE}))")

ITER_NUM=`cat ${MODEL_PATH}/latest_checkpointed_iteration.txt`
if [ ${#ITER_NUM} -lt 7 ] ; then
    ITER=$(printf "%07d" $ITER_NUM)
else
    ITER=$ITER_NUM
fi

TOTAL_SIZE=$(find ${MODEL_PATH}/iter_${ITER}/*/model_optim_rng.pt | wc -l)
PP_SIZE=$(find ${MODEL_PATH}/iter_${ITER}/*/model_optim_rng.pt | grep mp_rank_00 | wc -l)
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
    --tokenizer-type HFTokenizer \
    --vocab-file $TOK_MODEL \
    --num-layers $NUM_LAYER \
    --hidden-size $HIDDEN_SIZE \
    --num-attention-heads $NUM_ATTENTION_HEADS \
    --seq-length 2048 \
    --max-position-embeddings 2048 \
    --micro-batch-size 8 \
    --load $CHECKPOINT_PATH \
    --save $MODEL_PATH/merged \
    --target-pipeline-model-parallel-size 1 \
    --bf16"

# llama_options=" \
#     --position-embedding-type rope \
#     --use-rotary-position-embeddings \
#     --no-query-key-layer-scaling \
#     --group-query-attention \
#     --num-query-groups 8 \
#     --swiglu \
#     --untie-embeddings-and-output-weights \
#     --disable-bias-linear \
#     --use-rotary-position-embeddings \
#     --normalization RMSNorm \
#     --layernorm-epsilon 1e-6
#     "
# # if you want to convert LLaMA arch, use this line
# options+=${llama_options}

run_cmd="PYTHONPATH=$PWD python -u $PWD/tools/merge/merge_tp_partitions.py ${options}"

echo $run_cmd

LOG_PATH=$PWD/logs
ENROOT_IMAGE_PATH=$PWD/enroot_image

if command -v srun &> /dev/null; then
    srun -l \
        --no-container-mount-home \
        --container-image="$ENROOT_IMAGE_PATH/megatron+22.11.sqsh" \
        --container-mounts="/t1data:/t1data" \
        --output=$LOG_PATH/%j.%x.log \
        bash -c "$run_cmd"
else
    bash -c "$run_cmd"
fi
set +x
