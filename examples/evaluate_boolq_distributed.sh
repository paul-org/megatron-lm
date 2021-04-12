#!/bin/bash

# fix below paths
PRETRAINED_CHECKPOINT=checkpoints_path
TOK_MODEL=tokenizer_path


GPUS_PER_NODE=4
NNODES=1
WORLD_SIZE=$(($GPUS_PER_NODE*$NNODES))

TENSOR_MP_SIZE=2
PIPELINE_MP_SIZE=2

DISTRIBUTED_ARGS="--nproc_per_node $GPUS_PER_NODE \
                  --nnodes $NNODES \
                  --node_rank 0 \
                  --master_addr localhost \
                  --master_port 6000"

TRAIN_DATA="subtask-dataset/glue/Train_BoolQ.tsv"
VALID_DATA="subtask-dataset/glue/Test_BoolQ.tsv"

export NCCL_SOCKET_IFNAME=eth0
export NCCL_IB_DISABLE=1

python -m pip install tokenizers

python -m torch.distributed.launch $DISTRIBUTED_ARGS tasks/main.py \
    --task boolq \
    --seed 1234 \
    --valid-data $VALID_DATA \
    --tokenizer-type KoGPTTokenizer \
    --tokenizer-file $TOK_MODEL \
    --pretrained-checkpoint $PRETRAINED_CHECKPOINT \
    --tensor-model-parallel-size $TENSOR_MP_SIZE \
    --pipeline-model-parallel-size $PIPELINE_MP_SIZE \
    --num-layers 24 \
    --hidden-size 1920 \
    --num-attention-heads 16 \
    --seq-length 512 \
    --max-position-embeddings 1024 \
    --micro-batch-size 1 \
    --checkpoint-activations \
    --log-interval 10 \
    --fp16 \
    --epochs 0 \
    --load outputs \
    --scaled-upper-triang-masked-softmax-fusion true
