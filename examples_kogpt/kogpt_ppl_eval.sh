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
VALID_DATA=$1
echo $VALID_DATA
VOCAB_FILE=tokenizer/kogpt2.5.0_tokenizer-51200.json
PRETRAINED_CHECKPOINT=checkpoints/gpt3_8B_2.5

python -m torch.distributed.launch $DISTRIBUTED_ARGS tasks/main.py \
               --task KOGPT_PPL \
               --finetune \
               --seed 1234 \
               --valid-data $VALID_DATA \
               --tokenizer-type KoGPTTokenizer \
               --tokenizer-file $VOCAB_FILE \
               --load $PRETRAINED_CHECKPOINT \
               --tensor-model-parallel-size $TENSOR_MP_SIZE \
               --pipeline-model-parallel-size $PIPELINE_MP_SIZE \
               --num-layers 36 \
               --hidden-size 4096 \
               --num-attention-heads 32 \
               --micro-batch-size 64 \
               --seq-length 1024 \
               --max-position-embeddings 2048 \
               --log-interval 10 \
               --eval-interval 100 \
               --eval-iters 50 \
               --fp16 \
               --scaled-upper-triang-masked-softmax-fusion true
