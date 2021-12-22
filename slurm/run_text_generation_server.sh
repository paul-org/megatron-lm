#!/bin/bash
#SBATCH --job-name=serv_textgen
#SBATCH --nodes=<SLURM_NNODES>
#SBATCH --gpus-per-node=<SLURM_GPUS_PER_NODE>
#SBATCH --ntasks-per-node=<SLURM_TASKS_PER_NODE>
#SBATCH --output=logs/%j.%x.info.log
#SBATCH --error=logs/%j.%x.error.log

export MASTER_ADDR=`hostname -i | cut -d' ' -f1`
export MASTER_PORT=`comm -23 <(seq 49152 65535 | sort) <(ss -Htan | awk '{print $4}' | cut -d':' -f2 | sort -u) | shuf | head -n 1`
export WORLD_SIZE=$((SLURM_JOB_NUM_NODES * SLURM_GPUS_PER_NODE))
TP=<tensor parallel size>
PP=<pipeline parallel size>

CHECKPOINT_PATH=<checkpoint path>

LOG_PATH=$PWD/logs
ENROOT_IMAGE_PATH=$PWD/enroot_image
TOK_PATH=$PWD/tokenizer/kogpt2.5.0_tokenizer-51200.json

run_cmd="python $PWD/tools/run_text_generation_server.py \
       --tensor-model-parallel-size $TP \
       --pipeline-model-parallel-size $PP \
       --num-layers <number of layers> \
       --hidden-size <size of a hidden layer> \
       --load $CHECKPOINT_PATH \
       --num-attention-heads <number of attention heads> \
       --max-position-embeddings 1024 \
       --tokenizer-type KoGPTTokenizer \
       --fp16 \
       --micro-batch-size 1 \
       --seq-length 1024 \
       --out-seq-length 128 \
       --temperature 1.0 \
       --tokenizer-type KoGPTTokenizer \
       --tokenizer-file $TOK_PATH \
       --top_p 0.9 \
       --seed 42 "

srun -l \
     --container-image="$ENROOT_IMAGE_PATH/megatron+0.3.sqsh" \
     --container-mounts="/t2slurm:/t2slurm,/tmp/enroot-data/user-$UID:/tmp" \
     --output=$LOG_PATH/%j.%x.log \
     sh -c "$run_cmd"
