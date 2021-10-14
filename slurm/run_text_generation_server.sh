#!/bin/bash
#SBATCH --job-name=serv_textgen
#SBATCH --nodes=1
#SBATCH --gpus-per-node=4
#SBATCH --ntasks-per-node=1
#SBATCH --output=logs/%j.%x.info.log
#SBATCH --error=logs/%j.%x.error.log

CHECKPOINT_PATH=<checkpoint path>

LOG_PATH=$PWD/logs
ENROOT_IMAGE_PATH=$PWD/enroot_image
TOK_PATH=$PWD/tokenizer/kogpt2.5.0_tokenizer-51200.json

DISTRIBUTED_ARGS="--nproc_per_node $SLURM_GPUS_PER_NODE \
                  --nnodes 1 \
                  --node_rank 0 \
                  --master_addr localhost \
                  --master_port 6000"

run_cmd="python -m torch.distributed.launch $DISTRIBUTED_ARGS $PWD/tools/run_text_generation_server.py \
       --tensor-model-parallel-size $SLURM_GPUS_PER_NODE \
       --pipeline-model-parallel-size 1 \
       --num-layers 40 \
       --hidden-size 6144 \
       --load $CHECKPOINT_PATH \
       --num-attention-heads 48 \
       --max-position-embeddings 1024 \
       --tokenizer-type KoGPTTokenizer \
       --fp16 \
       --micro-batch-size 1 \
       --seq-length 1024 \
       --out-seq-length 128 \
       --temperature 1.0 \
       --tokenizer-file $TOK_PATH \
       --top_p 0.9 \
       --seed 42 "

srun -l \
     --container-image="$ENROOT_IMAGE_PATH/megatron+0.3.sqsh" \
     --container-mounts="/t2slurm:/t2slurm,/tmp/enroot-data/user-$UID:/tmp" \
     --output=$LOG_PATH/%j.%x.log \
     sh -c "$run_cmd"
