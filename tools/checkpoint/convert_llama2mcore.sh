#!/bin/bash
#SBATCH --job-name=convert_llama2mcore
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --output=logs/%j.%x.info.log
#SBATCH --error=logs/%j.%x.error.log

export CUDA_DEVICE_MAX_CONNECTIONS=1

TARGET_TP_SIZE=<TARGET_TP_SIZE>
TARGET_PP_SIZE=<TARGET_PP_SIZE>
LOAD_DIR=$1/hf
SAVE_DIR=$1
MEGATRON_DIR=$PWD
VOCAB_SIZE=128256  # Llama 3

options=" \
    --model-type GPT \
    --loader=llama_mistral \
    --saver=mcore \
    --load-dir=${LOAD_DIR} \
    --save-dir=${SAVE_DIR} \
    --megatron-path=${MEGATRON_DIR} \
    --target-tensor-parallel-size=${TARGET_TP_SIZE} \
    --target-pipeline-parallel-size=${TARGET_PP_SIZE} \
    --true-vocab-size=${VOCAB_SIZE} \
    --checkpoint-type=hf \
    --model-size <MODEL_SIZE> \
    --tokenizer-model ${LOAD_DIR} \
    --bf16 \
    "

run_cmd="python -u $PWD/tools/checkpoint/convert.py ${options}"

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
