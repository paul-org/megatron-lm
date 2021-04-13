#!/bin/bash

GPUS_PER_NODE=8
NNODES=1
WORLD_SIZE=$(($GPUS_PER_NODE*$NNODES))

TENSOR_MP_SIZE=8
PIPELINE_MP_SIZE=1

DISTRIBUTED_ARGS="--nproc_per_node $GPUS_PER_NODE \
                  --nnodes $NNODES \
                  --node_rank 0 \
                  --master_addr localhost \
                  --master_port 6000"

# fix below paths
TRAIN_DATA="../subtask-dataset/glue/Train_BoolQ.tsv"
VALID_DATA="../subtask-dataset/glue/Test_BoolQ.tsv"
VOCAB_FILE=tokenizer/kogpt2.5.0_tokenizer-51200.json
PRETRAINED_CHECKPOINT=checkpoints/gpt3_8B_2.5
CHECKPOINT_PATH=checkpoints/boolq

# export NCCL_SOCKET_IFNAME=eth0
# export NCCL_TREE_THRESHOLD=0
# export NCCL_IB_DISABLE=1
# export NCCL_DEBUG=INFO

python -m torch.distributed.launch $DISTRIBUTED_ARGS tasks/main.py \
               --task boolq \
               --finetune \
               --seed 1234 \
               --train-data $TRAIN_DATA \
               --valid-data $VALID_DATA \
               --tokenizer-type KoGPTTokenizer \
               --tokenizer-file $VOCAB_FILE \
               --epochs 50 \
               --pretrained-checkpoint $PRETRAINED_CHECKPOINT \
               --tensor-model-parallel-size $TENSOR_MP_SIZE \
               --pipeline-model-parallel-size $PIPELINE_MP_SIZE \
               --num-layers 36 \
               --hidden-size 4096 \
               --num-attention-heads 32 \
               --micro-batch-size 2 \
               --checkpoint-activations \
               --lr 0.5e-5 \
               --lr-decay-style linear \
               --lr-warmup-fraction 0.065 \
               --seq-length 512 \
               --max-position-embeddings 1024 \
               --save-interval 3500 \
               --save $CHECKPOINT_PATH \
               --tensorboard-dir $CHECKPOINT_PATH \
               --log-interval 10 \
               --eval-interval 200 \
               --eval-iters 500 \
               --weight-decay 1.0e-1 \
               --clip-grad 1.0 \
               --hidden-dropout 0.1 \
               --attention-dropout 0.1 \
               --fp16 \
               --scaled-upper-triang-masked-softmax-fusion true
