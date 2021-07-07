#!/bin/bash
#SBATCH --job-name=merge_test_generation
#SBATCH --nodes=1
#SBATCH --gpus-per-node=4
#SBATCH --ntasks-per-node=4
#SBATCH --output=logs/%j.%x.info.log
#SBATCH --error=logs/%j.%x.error.log

# # iter
iter=0095980
model_path=$PWD/checkpoints/gpt3_1B_0.1.6_megatron2.4
LOG_PATH=$PWD/logs
ENROOT_IMAGE_PATH=$PWD/enroot_image

# generation
WORLD_SIZE=$((SLURM_JOB_NUM_NODES * SLURM_GPUS_PER_NODE))
MP_SIZE=4
MASTER_ADDR=localhost
MASTER_PORT=6000
NODE_RANK=0
TOK_MODEL=$PWD/tokenizer/kogpt2.5.0_tokenizer-51200.json
CHECKPOINT_PATH=${model_path}/pp_merged
#CHECKPOINT_PATH=${model_path}/pp_merged/merged

options=" \
    --tensor-model-parallel-size $MP_SIZE \
    --tokenizer-type KoGPTTokenizer \
    --tokenizer-file $TOK_MODEL \
    --num-layers 24 \
    --hidden-size 1920 \
    --num-attention-heads 16 \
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

srun -l \
    --container-image="$ENROOT_IMAGE_PATH/megatron+21.05-py3.sqsh" \
    --container-mounts="/t2slurm:/t2slurm" \
    --output=$LOG_PATH/%j.merge.e$EPOCHS.log \
    sh -c "$run_cmd"
set +x
