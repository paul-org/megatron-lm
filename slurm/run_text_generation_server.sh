#!/bin/bash
#SBATCH --job-name=serv_textgen
#SBATCH --nodes=1
#SBATCH --cpus-per-task=16
#SBATCH --gpus-per-node=8
#SBATCH --ntasks-per-node=8
#SBATCH --output=logs/%j.%x.info.log
#SBATCH --error=logs/%j.%x.error.log
#SBATCH --time=12:00:00

source $PWD/slurm/common.sh

TP=8
PP=1

CHECKPOINT_PATH=/t1data/project/checkpoints/gpt3_39B_20230503/pp_merged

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
        --position-embedding-type learned_absolute \
        --bf16 \
        --micro-batch-size 1 \
        --tokenizer-type HFTokenizer \
        --vocab-file $TOK_PATH \
        --temperature 1.0 \
        --top_k 1 \
        --seed 42 \
        --exit-on-missing-checkpoint "

srun -l \
     --no-container-mount-home \
     --container-image="$ENROOT_IMAGE_PATH/megatron+23.08.sqsh" \
     --container-mounts="/t1data:/t1data,/tmp/enroot-data/user-$UID:/tmp" \
     --output=$LOG_PATH/%j.%x.log \
     sh -c "$run_cmd"
