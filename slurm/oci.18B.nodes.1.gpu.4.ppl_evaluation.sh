#!/bin/bash
#SBATCH --job-name=18B-v2021.7.23-ppl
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
export WORLD_SIZE=$((SLURM_JOB_NUM_NODES * SLURM_GPUS_PER_NODE))
export NCCL_DEBUG=INFO
export NCCL_IB_GID_INDEX=3
export NCCL_IB_HCA=mlx5_0,mlx5_2,mlx5_6,mlx5_8,mlx5_10,mlx5_12,mlx5_14,mlx5_16
if [ "${HOSTNAME}" -eq "true-martin-bastion" ]; then
	echo "================"
	echo " OCI (Frankfurt)"
	echo "================"
	export NCCL_IB_SL=5
elif [ "${HOSTNAME}" -eq "full-egret-bastion" ]; then
	echo "================"
	echo " OCI (Sanjose)"
	echo "================"
	DIR=`pwd`
	export coll_hcoll_enable=0
	export HCOLL_ENABLE_MCAST_ALL=0
	export NCCL_ALGO=Ring
	export NCCL_IB_GID_INDEX=3
	export NCCL_IB_QPS_PER_CONNECTION=16
	export NCCL_IB_SL=0
	export NCCL_IB_TC=41
	export NCCL_IGNORE_CPU_AFFINITY=1
	export NCCL_TOPO_FILE=$DIR/slurm/topo-flattened.xml
	export UCX_NET_DEVICES=enp45s0f0
	export UCX_TLS=tcp
else
	echo "Check Cluster setting"
	exit 1
fi

LOG_PATH=$DIR/logs
DATA_VERSION=2021.7.23
ENROOT_IMAGE_PATH=$DIR/enroot_image
PRETRAINED_CHECKPOINT=$DIR/checkpoints/gpt3_18B_${DATA_VERSION}/pp_merged
TOK_PATH=$DIR/tokenizer/kogpt2.5.0_tokenizer-51200.json
TEST_CORPUS=$1
TEST_CORPUS_PATH=/t2slurm/dataset/${DATA_VERSION}/BIN/sampled_test/${TEST_CORPUS}_text_document

TENSOR_MP_SIZE=4
PIPELINE_MP_SIZE=1

options=" \
		--task ppl \
		--seed 1234 \
		--valid-data $TEST_CORPUS_PATH \
		--data-impl mmap \
		--tokenizer-type KoGPTTokenizer \
		--tokenizer-file $TOK_PATH \
		--pretrained-checkpoint $PRETRAINED_CHECKPOINT \
		--tensor-model-parallel-size $TENSOR_MP_SIZE \
		--pipeline-model-parallel-size $PIPELINE_MP_SIZE \
		--num-layers 40 \
		--hidden-size 6144 \
		--num-attention-heads 48 \
		--micro-batch-size 16 \
		--seq-length 1024 \
		--max-position-embeddings 1024 \
		--log-interval 10 \
		--eval-interval 100 \
		--eval-iters 50 \
		--fp16 \
		--no-load-optim \
		--no-load-rng \
		"


run_cmd="python -u $DIR/tasks_kogpt/main.py $options"

if [ ! -f $ENROOT_IMAGE_PATH/megatron+0.3.sqsh ]; then
	echo "The enroot image does not exist."
	exit
fi

echo MASTER_ADDR:$MASTER_ADDR
echo MASTER_PORT:$MASTER_PORT
echo WORLD_SIZE:$WORLD_SIZE
echo SLURM_NTASKS:$SLURM_NTASKS
echo PPL_CORPUS:$VALID_DATA
echo $run_cmd

PPL_LOG_PATH=$LOG_PATH/gpt3_18B_${DATA_VERSION}_ppl
if [ ! -d "$PPL_LOG_PATH" ]; then
	mkdir $PPL_LOG_PATH
fi

srun -l \
     --container-image="$ENROOT_IMAGE_PATH/megatron+0.3.sqsh" \
     --container-mounts="/t2slurm:/t2slurm" \
	 --output=$PPL_LOG_PATH/%j.$TEST_CORPUS.%x.log \
     sh -c "$run_cmd"
set +x
