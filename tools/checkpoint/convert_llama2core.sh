#!/bin/bash
#SBATCH --job-name=convert_llama2core
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --output=logs/%j.%x.info.log
#SBATCH --error=logs/%j.%x.error.log

export CUDA_DEVICE_MAX_CONNECTIONS=1

LOAD_DIR=$1/hf
SAVE_DIR=$1
MEGATRON_DIR=$PWD

options=" \
    --model-type GPT \
    --loader=llama_mistral \
    --saver=core \
    --load-dir=${LOAD_DIR} \
    --save-dir=${SAVE_DIR} \
    --megatron-path=${MEGATRON_DIR} \
    --checkpoint-type=hf \
    --model-size <MODEL_SIZE> \
    --tokenizer-model ${LOAD_DIR} \
    --bf16 \
    "

run_cmd="PYTHONPATH=$PWD python -u $PWD/tools/checkpoint/convert.py ${options}"

echo $run_cmd

LOG_PATH=$PWD/logs
ENROOT_IMAGE_PATH=$PWD/enroot_image

if command -v srun &> /dev/null; then
    srun -l \
        --no-container-mount-home \
        --container-image="$ENROOT_IMAGE_PATH/megatron+25.04.sqsh" \
        --container-mounts="/t1data:/t1data,/sas_data:/sas_data" \
        --output=$LOG_PATH/%j.%x.log \
        bash -c "$run_cmd"
else
    bash -c "$run_cmd"
fi
set +x
