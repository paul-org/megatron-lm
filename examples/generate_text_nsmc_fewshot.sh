#!/bin/bash

CHECKPOINT_PATH=checkpoint/7.5B.gbs.512.actual_train_old_data_west
TOK_MODEL=./tools/kogpt2.2.2_tokenizer-51200-balanced_x10.json

GPUS_PER_NODE=8
NNODES=1
WORLD_SIZE=$(($GPUS_PER_NODE*$NNODES))

MP_SIZE=8
PIPE_SIZE=1

DISTRIBUTED_ARGS="--nproc_per_node $GPUS_PER_NODE \
                  --nnodes $NNODES \
                  --node_rank 0 \
                  --master_addr localhost \
                  --master_port 6005"

DIR=`pwd`
SAMPLE_FILE=$DIR/tasks/nsmc/fewshot/fewshot_samples_generation.txt
SAMPLE_OUTPUT_FILE=$DIR/tasks/nsmc/fewshot/fewshot_samples_generation_result.txt

python /opt/conda/lib/python3.8/site-packages/torch/distributed/launch.py $DISTRIBUTED_ARGS tools/generate_samples_gpt.py \
       --tensor-model-parallel-size $MP_SIZE \
       --pipeline-model-parallel-size $PIPE_SIZE \
       --num-layers 36 \
       --hidden-size 4096 \
       --load $CHECKPOINT_PATH \
       --num-attention-heads 32 \
       --out-seq-length 1024  \
       --seq-length 2048 \
       --max-position-embeddings 2048 \
       --tokenizer-type KoGPTTokenizer \
       --fp16 \
       --micro-batch-size 16 \
       --temperature 1.0 \
       --tokenizer-file $TOK_MODEL  \
       --sample-input-file $SAMPLE_FILE \
       --sample-output-file $SAMPLE_OUTPUT_FILE \
       --top_p 0.9 \
       --multiline-sample \
       --recompute
