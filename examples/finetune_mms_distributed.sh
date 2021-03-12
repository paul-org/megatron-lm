#!/bin/bash

# fix below paths
PRETRAINED_CHECKPOINT=checkpoints_path
TOK_MODEL=tokenizer_path
CHECKPOINT_PATH=checkpoints/mms


GPUS_PER_NODE=8
NNODES=1
WORLD_SIZE=$(($GPUS_PER_NODE*$NNODES))

MP_SIZE=2
PIPE_SIZE=2

DISTRIBUTED_ARGS="--nproc_per_node $GPUS_PER_NODE \
                  --nnodes $NNODES \
                  --node_rank 0 \
                  --master_addr localhost \
                  --master_port 6000"

TRAIN_DATA="subtask-dataset/in_house_data/marketing_mms/train.csv"
VALID_DATA="subtask-dataset/in_house_data/marketing_mms/test.csv"

export NCCL_SOCKET_IFNAME=eth0
# export NCCL_TREE_THRESHOLD=0
export NCCL_IB_DISABLE=1
export NCCL_DEBUG=INFO


python -m pip install tokenizers

python -m torch.distributed.launch $DISTRIBUTED_ARGS tasks/main.py \
    --task mms \
    --finetune \
    --seed 1234 \
    --pretrained-checkpoint $PRETRAINED_CHECKPOINT \
    --train-data $TRAIN_DATA \
    --valid-data $VALID_DATA \
    --tokenizer-type KoGPTTokenizer \
    --tokenizer-file $TOK_MODEL \
    --epochs 100 \
    --tensor-model-parallel-size $MP_SIZE \
    --pipeline-model-parallel-size $PIPE_SIZE \
    --num-layers 24 \
    --hidden-size 1920 \
    --num-attention-heads 16 \
    --seq-length 1024 \
    --max-position-embeddings 1024 \
    --micro-batch-size 30 \
    --checkpoint-activations \
    --lr 1.0e-5 \
    --lr-decay-style linear \
    --lr-warmup-fraction 0.065 \
    --save-interval 1000 \
    --save $CHECKPOINT_PATH \
    --tensorboard-dir $CHECKPOINT_PATH \
    --log-interval 10 \
    --weight-decay 1.0e-1 \
    --clip-grad 1.0 \
    --hidden-dropout 0.1 \
    --attention-dropout 0.1 \
    --eval-interval 1000 \
    --eval-iters 100 \
    --fp16 \
    --eod-mask-loss \
    --scaled-upper-triang-masked-softmax-fusion true
