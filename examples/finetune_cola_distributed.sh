#!/bin/bash

# fix below paths
PRETRAINED_CHECKPOINT=checkpoints_path
TOK_MODEL=tokenizer_path

GPUS_PER_NODE=8
NNODES=1
WORLD_SIZE=$(($GPUS_PER_NODE*$NNODES))

TENSOR_MP_SIZE=2
PIPELINE_MP_SIZE=2

DISTRIBUTED_ARGS="--nproc_per_node $GPUS_PER_NODE \
                  --nnodes $NNODES \
                  --node_rank 0 \
                  --master_addr localhost \
                  --master_port 6000"

TRAIN_DATA="../subtask-dataset/cola/NIKL_CoLA_in_domain_train.tsv"
VALID_DATA="../subtask-dataset/cola/NIKL_CoLA_in_domain_dev.tsv"
VOCAB_FILE="../tokenizer/kogpt2.2.2_tokenizer-51200-balanced_x10.json"
PRETRAINED_CHECKPOINT=../checkpoints/230k
CHECKPOINT_PATH=../checkpoints/cola

export NCCL_SOCKET_IFNAME=eth0
# export NCCL_TREE_THRESHOLD=0
export NCCL_IB_DISABLE=1
export NCCL_DEBUG=INFO

CHECKPOINT_PATH=checkpoints/qpairs

python -m torch.distributed.launch $DISTRIBUTED_ARGS tasks/main.py \
               --task cola \
               --finetune \
               --seed 1234 \
               --train-data $TRAIN_DATA \
               --valid-data $VALID_DATA \
               --tokenizer-type KoGPTTokenizer \
               --tokenizer-file $VOCAB_FILE \
               --epochs 10 \
               --pretrained-checkpoint $PRETRAINED_CHECKPOINT \
               --tensor-model-parallel-size $TENSOR_MP_SIZE \
               --pipeline-model-parallel-size $PIPELINE_MP_SIZE \
               --num-layers 24 \
               --hidden-size 1920 \
               --num-attention-heads 16 \
               --seq-length 512 \
               --max-position-embeddings 1024 \
               --micro-batch-size 16 \
               --checkpoint-activations \
               --lr 5.0e-5 \
               --lr-decay-style linear \
               --lr-warmup-fraction 0.065 \
               --save-interval 100000 \
               --save $CHECKPOINT_PATH \
               --tensorboard-dir $CHECKPOINT_PATH \
               --log-interval 10 \
               --eval-interval 100 \
               --eval-iters 50 \
               --weight-decay 1.0e-1 \
               --clip-grad 1.0 \
               --hidden-dropout 0.1 \
               --attention-dropout 0.1 \
               --fp16 \
               --scaled-upper-triang-masked-softmax-fusion true
