#!/bin/bash
#SBATCH --job-name=eval
#SBATCH --nodes=1
#SBATCH --gpus-per-node=8
#SBATCH --ntasks-per-node=1
#SBATCH --output=logs/%j.%x.info.log
#SBATCH --error=logs/%j.%x.error.log

export OMP_NUM_THREADS=1

CHECKPOINT_PATH=<checkpoint path>

DIR=`pwd`
LOG_PATH=$DIR/logs
ENROOT_IMAGE_PATH=$DIR/enroot_image
TOK_PATH=$DIR/tokenizer/kogpt2.5.0_tokenizer-51200.json

DISTRIBUTED_ARGS="--nproc_per_node 8 \
                  --nnodes 1 \
                  --node_rank 0 \
                  --master_addr localhost \
                  --master_port 6000"

run_cmd="python -m torch.distributed.launch $DISTRIBUTED_ARGS $DIR/tools/generate_samples_gpt.py \
       --tensor-model-parallel-size 8 \
       --num-layers 36 \
       --hidden-size 4096 \
       --load $CHECKPOINT_PATH \
       --num-attention-heads 32 \
       --max-position-embeddings 2048 \
       --tokenizer-type KoGPTTokenizer \
       --tokenizer-file $TOK_PATH \
       --fp16 \
       --micro-batch-size 1 \
       --seq-length 2048 \
       --out-seq-length 256 \
       --temperature 1.0 \
       --sample-input-file $DIR/examples/samples.txt \
       --sample-output-file $DIR/examples/samples.txt.out \
       --multiline-sample \
       --top_p 0.9 \
       --finetune \
       --recompute"

srun -l \
     --container-image="$ENROOT_IMAGE_PATH/megatron+0.2.sqsh" \
     --container-mounts="/t2slurm:/t2slurm,/tmp/enroot-data/user-$UID:/tmp" \
     --output=$LOG_PATH/%j.%x.log \
     ${DIR}/slurm/bind.sh --cluster=oci --ib=single sh -c "$run_cmd"
