#!/bin/bash
#SBATCH --job-name=qwen_convert
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-task=8
#SBATCH --output=logs/%j.%x.info
#SBATCH --error=logs/%j.%x.error.log

# Load necessary modules (adjust as needed for your system)
# module load ...

# Set environment variables (if not already set)
export WORLD_SIZE=${SLURM_NNODES}
export RANK=${SLURM_NODEID}
export MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
export MASTER_PORT=${MASTER_PORT:-6000}

# Model conversion parameters (example values, modify as needed)
MODEL_SIZE=A22B
LOAD_DIR=$1
SAVE_DIR=$1/hf
USE_CUDA=${USE_CUDA:-"true"}
PR=${PR:-"bf16"}
HF_DIR=$2
ENROOT_IMAGE_PATH=$PWD/enroot_image
export MEGATRON_PATH=$PWD
export MOUNT="/t1data:/t1data,/sas_data:/sas_data,/tmp/enroot-data/user-$UID:/tmp"
# Launch the conversion script
srun -l \
    --no-container-mount-home \
    --container-image="$ENROOT_IMAGE_PATH/megatron+25.02.sqsh" \
    --container-mounts="${MOUNT}" \
    --output=$PWD/logs/%j.%x.log \
    bash ${MEGATRON_PATH}/tools/checkpoint/distributed_checkpoints_convertor/scripts/qwen3/run_A22B_16xH20.sh \
    ${MODEL_SIZE} ${LOAD_DIR} ${SAVE_DIR} true ${USE_CUDA} ${PR} ${HF_DIR}