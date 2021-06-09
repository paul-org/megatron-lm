#!/bin/bash

export OMP_NUM_THREADS=1

GPUS_PER_NODE=8
NNODES=1
TENSOR_MP_SIZE=8
PIPELINE_MP_SIZE=1

DISTRIBUTED_ARGS="--nproc_per_node $GPUS_PER_NODE \
                  --nnodes $NNODES \
                  --node_rank 0 \
                  --master_addr localhost \
                  --master_port 6000"

# fix below paths
PRETRAINED_CHECKPOINT=checkpoints/gpt3_8B_2.2/
TOK_PATH=tokenizer/kogpt2.2.2_tokenizer-51200-balanced_x10.json

python -m torch.distributed.launch $DISTRIBUTED_ARGS tools/merge_mp_partitions.py \
                                --model-type GPT \
                                --tokenizer-type KoGPTTokenizer \
                                --tokenizer-file $TOK_PATH \
                                --load $PRETRAINED_CHECKPOINT \
                                --save $PRETRAINED_CHECKPOINT/merged \
                                --tensor-model-parallel-size $TENSOR_MP_SIZE \
                                --pipeline-model-parallel-size $PIPELINE_MP_SIZE \
                                --target-pipeline-model-parallel-size 2 \
                                --num-layers 36 \
                                --hidden-size 4096 \
                                --num-attention-heads 32 \
                                --micro-batch-size 8 \
                                --seq-length 2048 \
                                --max-position-embeddings 2048 \
