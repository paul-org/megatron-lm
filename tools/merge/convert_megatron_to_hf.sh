#!/bin/bash
#SBATCH --job-name=convert_megatron_to_hf
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --ntasks-per-node=1
#SBATCH --output=logs/%j.%x.info.log
#SBATCH --error=logs/%j.%x.error.log

LOG_PATH=$PWD/logs
ENROOT_IMAGE_PATH=$PWD/enroot_image

run_cmd="python -m pip install --target=$PWD/pip transformers && \
    export PYTHONPATH=$PWD/pip:$PYTHONPATH && \
    python -u $PWD/tools/merge/convert_megatron_gpt2_checkpoint.py $PWD/checkpoints/gpt3_1B_0.1.6/pp_merged/merged/iter_0095980/mp_rank_00/model_optim_rng.pt"

echo $run_cmd

srun -l \
    --container-image="$ENROOT_IMAGE_PATH/megatron+21.05-py3.sqsh" \
    --container-mounts="/t2slurm:/t2slurm" \
    --output=$LOG_PATH/%j.convert.e$EPOCHS.log \
    sh -c "$run_cmd"
set +x
