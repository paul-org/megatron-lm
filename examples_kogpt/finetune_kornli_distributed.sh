#!/bin/bash

# fix below paths
PRETRAINED_CHECKPOINT=checkpoints_path
TOK_MODEL=tokenizer_path
CHECKPOINT_PATH=checkpoints/kornli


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

# fix below paths
TRAIN_DATA="../subtask-dataset/kornli/multinli.train.ko.tsv"
VALID_DATA="../subtask-dataset/kornli/xnli.test.ko.tsv"
TOK_PATH=tokenizer/kogpt2.5.0_tokenizer-51200.json
PRETRAINED_CHECKPOINT=checkpoints/gpt3_8B_2.5
CHECKPOINT_PATH=checkpoints/kornli

export NCCL_SOCKET_IFNAME=eth0
# export NCCL_TREE_THRESHOLD=0
export NCCL_IB_DISABLE=1
export NCCL_DEBUG=INFO


python -m pip install tokenizers

python -m torch.distributed.launch $DISTRIBUTED_ARGS tasks/main.py \
               --task kornli \
               --finetune \
               --seed 1234 \
               --train-data $TRAIN_DATA \
               --valid-data $VALID_DATA \
               --tokenizer-type KoGPTTokenizer \
               --tokenizer-file $TOK_PATH \
               --epochs 5 \
               --pretrained-checkpoint $PRETRAINED_CHECKPOINT \
               --tensor-model-parallel-size $MP_SIZE \
               --pipeline-model-parallel-size $PIPE_SIZE \
               --num-layers 24 \
               --hidden-size 1920 \
               --num-attention-heads 16 \
               --seq-length 512 \
               --max-position-embeddings 1024 \
               --micro-batch-size 8 \
               --checkpoint-activations \
               --lr 5.0e-5 \
               --lr-decay-style linear \
               --lr-warmup-fraction 0.065 \
               --save-interval 50000 \
               --save $CHECKPOINT_PATH \
               --tensorboard-dir $CHECKPOINT_PATH \
               --log-interval 10 \
               --weight-decay 1.0e-1 \
               --clip-grad 1.0 \
               --hidden-dropout 0.1 \
               --attention-dropout 0.1 \
               --eval-interval 50000 \
               --eval-iters 50000 \
               --fp16 \
               --scaled-upper-triang-masked-softmax-fusion true
