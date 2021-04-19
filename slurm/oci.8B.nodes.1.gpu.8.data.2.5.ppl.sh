#!/bin/bash
#SBATCH --job-name=ppl-eval-8B
#SBATCH --nodes=1
#SBATCH --gpus-per-node=8
#SBATCH --ntasks-per-node=8
#SBATCH --output=logs/%j.%x.info.log
#SBATCH --error=logs/%j.%x.error.log

#############################
# train Megatron LM
# [check mode]  MODE=check sbatch slurm/oci.[size].nodes.[nodes].gpu.[gpus].sh
# [normal mode] sbatch slurm/oci.[size].nodes.[nodes].gpu.[gpus].sh
#############################

export MASTER_ADDR=`hostname -i | cut -d' ' -f1`
export MASTER_PORT=`comm -23 <(seq 49152 65535 | sort) <(ss -Htan | awk '{print $4}' | cut -d':' -f2 | sort -u) | shuf | head -n 1`
export WORLD_SIZE=$((SLURM_JOB_NUM_NODES * SLURM_GPUS_PER_NODE))
export NCCL_DEBUG=INFO
export NCCL_IB_GID_INDEX=3
export NCCL_IB_HCA=mlx5_0,mlx5_2,mlx5_6,mlx5_8,mlx5_10,mlx5_12,mlx5_14,mlx5_16
export NCCL_IB_SL=5


DIR=`pwd`
LOG_PATH=$DIR/logs
ENROOT_IMAGE_PATH=$DIR/enroot_image
PRETRAINED_CHECKPOINT=$DIR/checkpoint/7.5B.gbs.512.actual_train_ds2.5_ver3/
TOK_PATH=$DIR/tokenizer/kogpt2.5.0_tokenizer-51200.json
TEST_CORPUS=$1

TENSOR_MP_SIZE=8
PIPELINE_MP_SIZE=1

options=" \
		--task KOGPT_PPL \
		--finetune \
		--seed 1234 \
		--valid-data $TEST_CORPUS \
		--data-impl mmap \
		--tokenizer-type KoGPTTokenizer \
		--tokenizer-file $TOK_PATH \
		--load $PRETRAINED_CHECKPOINT \
		--tensor-model-parallel-size $TENSOR_MP_SIZE \
		--pipeline-model-parallel-size $PIPELINE_MP_SIZE \
		--num-layers 36 \
		--hidden-size 4096 \
		--num-attention-heads 32 \
		--micro-batch-size 8 \
		--seq-length 2048 \
		--max-position-embeddings 2048 \
		--log-interval 10 \
		--eval-interval 100 \
		--eval-iters 50 \
		--fp16 \
		--scaled-upper-triang-masked-softmax-fusion true \
		--no-load-optim \
		--no-load-rng \
		"


run_cmd="python -u $DIR/tasks/main.py $@ $options"

if [ ! -f $ENROOT_IMAGE_PATH/megatron+0.2.sqsh ]; then
	echo "The enroot image does not exist."
	exit
fi

echo MASTER_ADDR:$MASTER_ADDR
echo MASTER_PORT:$MASTER_PORT
echo WORLD_SIZE:$WORLD_SIZE
echo SLURM_NTASKS:$SLURM_NTASKS
echo PPL_CORPUS:$VALID_DATA
echo $run_cmd

srun -l \
     --container-image="$ENROOT_IMAGE_PATH/megatron+0.2.sqsh" \
     --container-mounts="/t2slurm:/t2slurm" \
     --output=$LOG_PATH/%j.%x.log \
     ${DIR}/slurm/bind-2.sh sh -c "$run_cmd"
set +x

