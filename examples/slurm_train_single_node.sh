#!/bin/sh

#############################
# train Megatron-LM
#############################
cd $HOME/Megatron-LM

#SBATCH --job-name=slum-singlenode-test
#SBATCH --wait-all-nodes=1
#SBATCH --nodes=1
#SBATCH --gres=gpu:2
#SBATCH --ntasks-per-node=2
##SBATCH --partition=hpc
#SBATCH --output=$HOME/log/%x.o%j
#SBATCH --error=$HOME/log/%x.e%j

echo "Start"
export MASTER_ADDR=$SLURMD_NODENAME
export MASTER_PORT=6000
export WORLD_SIZE=2
DIR=`pwd`
DATETIME=`date +'date_%y-%m-%d_time_%H-%M-%S'`
mkdir -p $DIR/logs
echo $MASTER_ADDR $MASTER_PORT $NODE_RANK $WORLD_SIZE $SLURM_NTASKS > dist.log
export NCCL_DEBUG=INFO
#export NCCL_IB_DISABLE=1
#export NCCL_SOCKET_IFNAME=bond0

DATA_PATH=$HOME/dataset/megatron/ko_wiki.train_text_document
CHECKPOINT_PATH=$HOME/Megatron-LM/slurm_test
TOK_PATH=$HOME/Megatron-LM/tools/kogpt2.2.2_tokenizer-51200-balanced_x10.json


options=" \
	--tensor-model-parallel-size 1 \
	--pipeline-model-parallel-size 2 \
	--num-layers 24 \
	--hidden-size 1024 \
	--num-attention-heads 16 \
	--micro-batch-size 4 \
	--global-batch-size 16 \
	--seq-length 1024 \
	--max-position-embeddings 1024 \
	--train-iters 5000000 \
	--lr-decay-iters 320000 \
    --tokenizer-file $TOK_PATH \
	--save ${CHECKPOINT_PATH} \
	--load ${CHECKPOINT_PATH} \
	--data-path ${DATA_PATH} \
	--data-impl mmap \
	--split 949,50,1 \
	--distributed-backend nccl \
	--lr 0.00015 \
	--lr-decay-style cosine \
	--min-lr 1.0e-5 \
	--weight-decay 1e-2 \
	--clip-grad 1.0 \
	--lr-warmup-fraction .01 \
	--checkpoint-activations \
	--log-interval 100 \
	--save-interval 10000 \
	--eval-interval 1000 \
	--eval-iters 10 \
    --fp16 "


run_cmd="python -u ${DIR}/pretrain_gpt.py $@ ${options}"
#Change the mount path of container depending on the environment (current : /t2slurm)
srun -l \
     --container-image "$HOME/enroot_image/megatron+0.2.sqsh" \
	 --container-mounts="/t2slurm:/t2slurm" \
     --container-name="megatron-gpt2-single-$USER" \
     --output=$DIR/logs/%x_%j_$DATETIME.log sh -c "${run_cmd}"
set +x

