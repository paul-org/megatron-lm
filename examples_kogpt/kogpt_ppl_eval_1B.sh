#!/bin/bash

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

# fix below paths
VALID_DATA=/home/ubuntu/dataset/ko_ppl/TEXT/ko_wiki.test.0001.txt
echo $VALID_DATA
PRETRAINED_CHECKPOINT=checkpoint/gpt2_1B_test_metalearn/
TOK_PATH=tokenizer/kogpt2.2.2_tokenizer-51200-balanced_x10.json

python -m torch.distributed.launch $DISTRIBUTED_ARGS tasks/main.py \
               --task KOGPT_PPL \
               --finetune \
               --seed 1234 \
               --valid-data $VALID_DATA \
               --tokenizer-type KoGPTTokenizer \
               --tokenizer-file $TOK_PATH \
               --load $PRETRAINED_CHECKPOINT \
               --tensor-model-parallel-size $TENSOR_MP_SIZE \
               --pipeline-model-parallel-size $PIPELINE_MP_SIZE \
               --num-layers 24 \
               --hidden-size 1920 \
               --num-attention-heads 16 \
               --micro-batch-size 64 \
               --seq-length 1024 \
               --max-position-embeddings 1024 \
               --log-interval 10 \
               --eval-interval 100 \
               --eval-iters 50 \
               --fp16 \
               --scaled-upper-triang-masked-softmax-fusion true \
               --no-load-optim \
               --no-load-rng
