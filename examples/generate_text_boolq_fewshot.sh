#!/bin/bash

CHECKPOINT_PATH=checkpoint/gpt2_1B_test_metalearn
TOK_MODEL=./tools/kogpt2.2.2_tokenizer-51200-balanced_x10.json

GPUS_PER_NODE=4
NNODES=1
WORLD_SIZE=$(($GPUS_PER_NODE*$NNODES))

MP_SIZE=2
PIPE_SIZE=2

DISTRIBUTED_ARGS="--nproc_per_node $GPUS_PER_NODE \
                  --nnodes $NNODES \
                  --node_rank 0 \
                  --master_addr localhost \
                  --master_port 6005"

DIR=`pwd`
SAMPLE_FILE=$DIR/tasks/ko_glue/boolq/fewshot/fewshot_samples.txt

python /opt/conda/lib/python3.8/site-packages/torch/distributed/launch.py $DISTRIBUTED_ARGS tools/generate_samples_gpt.py \
       --tensor-model-parallel-size $MP_SIZE \
       --pipeline-model-parallel-size $PIPE_SIZE \
       --num-layers 24 \
       --hidden-size 1920 \
       --load $CHECKPOINT_PATH \
       --num-attention-heads 16 \
       --out-seq-length 512  \
       --max-position-embeddings 1024 \
       --tokenizer-type KoGPTTokenizer \
       --fp16 \
       --micro-batch-size 1 \
       --seq-length 1024 \
       --temperature 1.0 \
       --tokenizer-file $TOK_MODEL  \
       --sample-input-file $SAMPLE_FILE \
       --top_p 0.9 \
       --multiline-sample \
       --recompute
