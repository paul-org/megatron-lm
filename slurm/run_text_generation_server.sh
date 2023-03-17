#!/bin/bash
#SBATCH --job-name=serv_textgen
#SBATCH --nodes=1
#SBATCH --cpus-per-task=16
#SBATCH --gpus-per-node=8
#SBATCH --ntasks-per-node=8
#SBATCH --output=logs/%j.%x.info.log
#SBATCH --error=logs/%j.%x.error.log

export MASTER_ADDR=`hostname -i | cut -d' ' -f1`
export MASTER_PORT=`comm -23 <(seq 49152 65535 | sort) <(ss -Htan | awk '{print $4}' | cut -d':' -f2 | sort -u) | shuf | head -n 1`
export WORLD_SIZE=$((SLURM_JOB_NUM_NODES * SLURM_GPUS_PER_NODE))
TP=8
PP=1

CHECKPOINT_PATH=/t1data/project/checkpoints/gpt3_39B_2022.12.15/pp_merged

LOG_PATH=$PWD/logs
ENROOT_IMAGE_PATH=$PWD/enroot_image
TOK_PATH=$PWD/tokenizer/kogpt_2021.8.6_tokenizer-102400.json

run_cmd="python $PWD/tools/run_text_generation_server.py \
        --tensor-model-parallel-size $TP \
        --pipeline-model-parallel-size $PP \
        --DDP-impl local \
        --num-layers 48 \
        --hidden-size 8192 \
        --load $CHECKPOINT_PATH \
        --num-attention-heads 64 \
        --max-position-embeddings 2048 \
        --seq-length 2048 \
        --out-seq-length 256 \
        --pos-embed sinusoidal \
        --tokenizer-type KoGPTTokenizer \
        --bf16 \
        --micro-batch-size 1 \
        --tokenizer-type KoGPTTokenizer \
        --vocab-file $TOK_PATH \
        --temperature 1.0 \
        --top_k 1 \
       --seed 42 "

srun -l \
     --no-container-mount-home \
     --container-image="$ENROOT_IMAGE_PATH/megatron+22.11.sqsh" \
     --container-mounts="/t1data:/t1data,/tmp/enroot-data/user-$UID:/tmp" \
     --output=$LOG_PATH/%j.%x.log \
     sh -c "$run_cmd"
