#!/bin/bash

export OMP_NUM_THREADS=1

GPUS_PER_NODE=8
NNODES=1
TENSOR_MP_SIZE=4
PIPELINE_MP_SIZE=2

DISTRIBUTED_ARGS="--nproc_per_node $GPUS_PER_NODE \
                  --nnodes $NNODES \
                  --node_rank 0 \
                  --master_addr localhost \
                  --master_port 6000"

# fix below paths
TOK_PATH=tokenizer/kogpt_2021.8.6_tokenizer-102400.json
PRETRAINED_CHECKPOINT=checkpoints/gpt3_8B_0.1.6

python -m torch.distributed.launch $DISTRIBUTED_ARGS tools/merge/merge_tp_partitions.py \
                                --model-type GPT \
                                --tokenizer-type KoGPTTokenizer \
                                --vocab-file $TOK_PATH \
                                --load $PRETRAINED_CHECKPOINT \
                                --save $PRETRAINED_CHECKPOINT/merged \
                                --tensor-model-parallel-size $TENSOR_MP_SIZE \
                                --pipeline-model-parallel-size $PIPELINE_MP_SIZE \
                                --num-layers 36 \
                                --hidden-size 4096 \
                                --num-attention-heads 32 \
                                --micro-batch-size 8 \
                                --seq-length 1024 \
                                --max-position-embeddings 1024 \
