export MASTER_ADDR=`hostname -i | cut -d' ' -f1`
export MASTER_PORT=`comm -23 <(seq 49152 65535 | sort) <(ss -Htan | awk '{print $4}' | cut -d':' -f2 | sort -u) | shuf | head -n 1`
export WORLD_SIZE=$((SLURM_JOB_NUM_NODES * SLURM_GPUS_PER_NODE))

# for sequence parallelism
export CUDA_DEVICE_MAX_CONNECTIONS=1
export PYTHONNOUSERSITE=1 # To prevent local environment import

LOG_PATH=$PWD/logs
ENROOT_IMAGE_PATH=$PWD/enroot_image
CHECKPOINT_PATH=$PWD/checkpoints/$SLURM_JOB_ID.$SLURM_JOB_NAME
IDX_PATH=$PWD/idx
TOK_PATH=/t1data/project/tokenizers/bbpe
TENSORBOARD_PATH=$PWD/tensorboard/$SLURM_JOB_ID.$SLURM_JOB_NAME

SEQ_LEN=16384
ROPE_BASE=500000