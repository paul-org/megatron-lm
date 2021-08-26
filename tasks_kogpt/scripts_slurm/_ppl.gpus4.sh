#!/bin/bash
#SBATCH --job-name=ppl_eval
#SBATCH --nodes=1
#SBATCH --gpus-per-node=4
#SBATCH --ntasks-per-node=4
#SBATCH --output=logs/%j.%x.info.log
#SBATCH --error=logs/%j.%x.error.log

#############################
# train Megatron LM
# [check mode]  MODE=check sbatch slurm/oci.[size].nodes.[nodes].gpu.[gpus].sh
# [normal mode] sbatch slurm/oci.[size].nodes.[nodes].gpu.[gpus].sh
#############################

HOSTNAME=`hostname`
export MASTER_ADDR=`hostname -i | cut -d' ' -f1`
export MASTER_PORT=`comm -23 <(seq 49152 65535 | sort) <(ss -Htan | awk '{print $4}' | cut -d':' -f2 | sort -u) | shuf | head -n 1`
export NCCL_DEBUG=INFO
export NCCL_IB_GID_INDEX=3
export NCCL_IB_HCA=mlx5_0,mlx5_2,mlx5_6,mlx5_8,mlx5_10,mlx5_12,mlx5_14,mlx5_16
DIR=`pwd`

MODEL_SIZE=$1
DATA_VERSION=$2
source "$DIR/tasks_kogpt/_args_gpt3.sh"
ENROOT_IMAGE_PATH=$DIR/enroot_image
TEST_CORPUS_PATH=$3
export WORLD_SIZE=$EVAL_WORLD_SIZE

options=" \
		--task ppl \
		--seed 1234 \
		--valid-data $TEST_CORPUS_PATH \
        --data-impl mmap \
        --micro-batch-size 16 \
        $EVAL_MODEL_ARGS
		"

run_cmd="python -u $DIR/tasks_kogpt/main.py $options"

if [ ! -f $ENROOT_IMAGE_PATH/megatron+21.05-py3.sqsh ]; then
	echo "The enroot image does not exist."
	exit
fi

echo WORLD_SIZE:$WORLD_SIZE
echo $run_cmd

LOG_PATH=$DIR/logs
PPL_LOG_PATH=$LOG_PATH/gpt3_${MODEL_SIZE}_${DATA_VERSION}_ppl
if [ ! -d "$PPL_LOG_PATH" ]; then
	mkdir $PPL_LOG_PATH
fi

TEST_CORPUS=`basename $TEST_CORPUS_PATH`
srun -l \
     --container-image="$ENROOT_IMAGE_PATH/megatron+21.05-py3.sqsh" \
     --container-mounts="/t2slurm:/t2slurm" \
	   --output=$PPL_LOG_PATH/%j.$TEST_CORPUS.%x.log \
     sh -c "$run_cmd"
set +x
