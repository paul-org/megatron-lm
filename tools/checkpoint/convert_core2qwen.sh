#!/bin/bash
#SBATCH --job-name=convert_core2qwen_hf
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem-per-gpu=96G
#SBATCH --output=logs/%j.%x.info.log
#SBATCH --error=logs/%j.%x.error.log

export CUDA_DEVICE_MAX_CONNECTIONS=1

LOAD_DIR=$1
SAVE_DIR=$1/hf
MEGATRON_DIR=$PWD
TOKENIZER_PATH=$(jq -r '.tokenizer_model' $LOAD_DIR/settings.json)
VOCAB_SIZE=`jq -r .vocab_size $TOKENIZER_PATH/tokenizer_config.json`
if [ -z "$VOCAB_SIZE" ] || [ "$VOCAB_SIZE" == "null" ]; then
    VOCAB_SIZE=`jq -r .vocab_size $TOKENIZER_PATH/config.json`
fi

options=" \
    --model-type GPT \
    --loader=core \
    --saver=qwen2_hf \
    --load-dir=${LOAD_DIR} \
    --save-dir=${SAVE_DIR} \
    --megatron-path=${MEGATRON_DIR} \
    --true-vocab-size=${VOCAB_SIZE} \
    --hf-tokenizer-path=${TOKENIZER_PATH} \
    "

run_cmd="PYTHONPATH=$PWD python -u $PWD/tools/checkpoint/convert.py ${options}"

echo $run_cmd

LOG_PATH=$PWD/logs
ENROOT_IMAGE_PATH=$PWD/enroot_image

if command -v srun &> /dev/null; then
    srun -l \
        --no-container-mount-home \
        --container-image="$ENROOT_IMAGE_PATH/megatron+24.10.sqsh" \
        --container-mounts="/t1data:/t1data,/sas_data:/sas_data" \
        --output=$LOG_PATH/%j.%x.log \
        bash -c "$run_cmd"
else
    bash -c "$run_cmd"
fi
set +x
