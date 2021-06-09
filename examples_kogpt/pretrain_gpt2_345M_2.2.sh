#!/bin/bash
#SBATCH --job-name=gpt2_345M_2.2
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --ntasks-per-node=1
#SBATCH --output=logs/%j.%x.info.log
#SBATCH --error=logs/%j.%x.error.log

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
CHECKPOINT_PATH=$DIR/checkpoints/gpt2_345M_2.2
IDX_PATH=$DIR/idx
TOK_PATH=tokenizer/kogpt2.2.2_tokenizer-51200-balanced_x10.json
TENSORBOARD_PATH=$CHECKPOINT_PATH

PREFIX=/t2slurm/dataset/megatron/BIN/2.2
CORPUS=( "daum_100" "everyone_corpus_spoken" "everyone_corpus_web" "everyone_corpus_written" "ko_petitions" "kowiki" \
          "namuwiki" "naver_100" "naver_news_culture" "naver_news_economy" "naver_news_politics" "naver_news_science" "naver_news_society" "naver_news_world" )
for ((idx=0; idx<${#CORPUS[@]}; ++idx)); do
    declare TRAIN_DATASET_$idx="$PREFIX/train/${CORPUS[idx]}.train_text_document"
    declare TEST_DATASET_$idx="$PREFIX/test/${CORPUS[idx]}.test_text_document"
done

TRAIN_DATASET_PATH="3 ${TRAIN_DATASET_0} 2 ${TRAIN_DATASET_1} 1 ${TRAIN_DATASET_2} 2 ${TRAIN_DATASET_3} 1 ${TRAIN_DATASET_4} 3 ${TRAIN_DATASET_5} \
                    1 ${TRAIN_DATASET_6} 3 ${TRAIN_DATASET_7} 2 ${TRAIN_DATASET_8} 2 ${TRAIN_DATASET_9} 2 ${TRAIN_DATASET_10} 2 ${TRAIN_DATASET_11} 2 ${TRAIN_DATASET_12} 2 ${TRAIN_DATASET_13}"
PPL_DATASET_PATH="${TEST_DATASET_0} ${TEST_DATASET_1} ${TEST_DATASET_2} ${TEST_DATASET_3} ${TEST_DATASET_4} ${TEST_DATASET_5} \
                ${TEST_DATASET_6} ${TEST_DATASET_7} ${TEST_DATASET_8} ${TEST_DATASET_9}"

options=" \
    --tensor-model-parallel-size 1 \
    --pipeline-model-parallel-size 1 \
    --num-layers 24 \
    --hidden-size 1024 \
    --num-attention-heads 16 \
    --micro-batch-size 4 \
    --global-batch-size 8 \
    --seq-length 1024 \
    --max-position-embeddings 1024 \
    --train-iters 100 \
    --lr-decay-iters 32000 \
    --tokenizer-file $TOK_PATH \
    --save $CHECKPOINT_PATH \
    --load $CHECKPOINT_PATH \
    --data-path $TRAIN_DATASET_PATH \
    --tensorboard-dir $TENSORBOARD_PATH \
    --data-impl mmap \
    --split 949,50,1 \
    --distributed-backend nccl \
    --lr 0.00015 \
    --min-lr 1.0e-5 \
    --lr-decay-style cosine \
    --weight-decay 1e-2 \
    --clip-grad 1.0 \
    --lr-warmup-fraction .01 \
    --checkpoint-activations \
    --log-interval 100 \
    --save-interval 10000 \
    --eval-interval 1000 \
    --eval-iters 10 \
    --fp16 "


run_cmd="python -u $DIR/pretrain_gpt.py $@ $options"

echo MASTER_ADDR:$MASTER_ADDR
echo MASTER_PORT:$MASTER_PORT
echo WORLD_SIZE:$WORLD_SIZE
echo SLURM_NTASKS:$SLURM_NTASKS
echo $run_cmd

srun -l \
     --container-image="$ENROOT_IMAGE_PATH/megatron+0.2.sqsh" \
     --container-mounts="/t2slurm:/t2slurm" \
     --output=$LOG_PATH/%j.%x.log \
     ${DIR}/slurm/bind-2.sh sh -c "$run_cmd"
set +x

