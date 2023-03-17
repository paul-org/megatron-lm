#!/bin/bash
#SBATCH --job-name=megatron-355M
#SBATCH --nodes=2
#SBATCH --gpus-per-node=2
#SBATCH --ntasks-per-node=2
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
#export NCCL_SOCKET_IFNAME=bond0

LOG_PATH=$PWD/logs
ENROOT_IMAGE_PATH=$PWD/enroot_image
CHECKPOINT_PATH=$PWD/checkpoint
IDX_PATH=$PWD/idx
TOK_PATH=$PWD/tokenizer/kogpt_2021.8.6_tokenizer-102400.json

PREFIX=$PWD/dataset
DATASET_0="$PREFIX/daum_100.train_text_document"
DATASET_1="$PREFIX/everyone_corpus_spoken.train_text_document"
DATASET_2="$PREFIX/everyone_corpus_web.train_text_document"
DATASET_3="$PREFIX/everyone_corpus_written.train_text_document"
DATASET_4="$PREFIX/ko_petitions.train_text_document"
DATASET_5="$PREFIX/kowiki.train_text_document"
DATASET_6="$PREFIX/namuwiki.train_text_document"
DATASET_7="$PREFIX/naver_100.train_text_document"
DATASET_8="$PREFIX/naver_news_culture.train_text_document"
DATASET_9="$PREFIX/naver_news_economy.train_text_document"
DATASET_10="$PREFIX/naver_news_politics.train_text_document"
DATASET_11="$PREFIX/naver_news_science.train_text_document"
DATASET_12="$PREFIX/naver_news_society.train_text_document"
DATASET_13="$PREFIX/naver_news_world.train_text_document"

echo MODE:$MODE
if [[ "$MODE" = "check" ]]; then
	DATASET_PATH="0.1 ${DATASET_5}"
else
	DATASET_PATH="3 ${DATASET_0} 2 ${DATASET_1} 1 ${DATASET_2} 2 ${DATASET_3} 1 ${DATASET_4} 3 ${DATASET_5} 2 ${DATASET_6} 3 ${DATASET_7} 2 ${DATASET_8} 2 ${DATASET_9} 2 ${DATASET_10} 2 ${DATASET_11} 2 ${DATASET_12} 2 ${DATASET_13}"
fi

options=" \
	--tensor-model-parallel-size 2 \
	--pipeline-model-parallel-size 2 \
    --sequence-parallel \
    --DDP-impl torch \
	--num-layers 24 \
	--hidden-size 1024 \
	--num-attention-heads 16 \
	--micro-batch-size 4 \
	--global-batch-size 16 \
	--seq-length 1024 \
	--max-position-embeddings 1024 \
	--train-iters 500000 \
	--lr-decay-iters 400000 \
    --tokenizer-type KoGPTTokenizer \
    --vocab-file $TOK_PATH \
	--save $CHECKPOINT_PATH \
	--load $CHECKPOINT_PATH \
	--data-path $DATASET_PATH \
	--data-impl mmap \
	--split 949,50,1 \
	--distributed-backend nccl \
	--lr 0.00015 \
	--lr-decay-style cosine \
	--min-lr 1.0e-5 \
	--weight-decay 1e-2 \
	--clip-grad 1.0 \
	--lr-warmup-fraction .01 \
	--recompute-activations \
	--log-interval 100 \
	--save-interval 10000 \
	--eval-interval 1000 \
	--eval-iters 10 \
	--idx-path $IDX_PATH \
    --fp16 "


run_cmd="python -u $PWD/pretrain_gpt.py $@ $options"

if [ ! -f $ENROOT_IMAGE_PATH/megatron+22.11.sqsh ]; then
	echo "The enroot image does not exist."
	exit
fi

echo MASTER_ADDR:$MASTER_ADDR
echo MASTER_PORT:$MASTER_PORT
echo WORLD_SIZE:$WORLD_SIZE
echo SLURM_NTASKS:$SLURM_NTASKS
echo $run_cmd

srun -l \
     --container-image="$ENROOT_IMAGE_PATH/megatron+22.11.sqsh" \
	 --container-mounts="/t1data:/t1data,/tmp/enroot-data/user-$UID:/tmp" \
     --output=$LOG_PATH/%j.%x.log \
	 ${PWD}/slurm/bind.sh sh -c "$run_cmd"
set +x
