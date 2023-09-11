#!/bin/bash
#SBATCH --job-name=convert_megatron_checkpoint_llama2
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --ntasks-per-node=1
#SBATCH --output=logs/%j.%x.info.log
#SBATCH --error=logs/%j.%x.error.log

MODEL_PATH=$1
TOK_PATH=$(cat $MODEL_PATH/settings.json | jq '.vocab_file' | tr -d '"')
LOG_PATH=$PWD/logs
ENROOT_IMAGE_PATH=$PWD/enroot_image

run_cmd="export PYTHONPATH=$PWD:$PYTHONPATH && \
    python $PWD/tools/merge/convert_megatron_checkpoint_llama2.py --print-checkpoint-structure --model_path ${MODEL_PATH} --tokenizer_path ${TOK_PATH}"

echo $run_cmd
# megatron+22.11.sqsh
# megatron+23.08.sqsh
if command -v srun &> /dev/null; then
    srun -l \
        --no-container-mount-home \
        --container-image="$ENROOT_IMAGE_PATH/megatron+23.08.sqsh" \
        --container-mounts="/t1data:/t1data" \
        --output=$LOG_PATH/%j.$SLURM_JOB_NAME.log \
        sh -c "$run_cmd"
else
    bash -c "$run_cmd"
fi
set +x
