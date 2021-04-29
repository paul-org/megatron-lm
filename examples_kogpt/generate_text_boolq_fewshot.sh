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
TOK_PATH=tokenizer/kogpt2.5.0_tokenizer-51200.json
CHECKPOINT_PATH=checkpoints/gpt3_8B_2.5

DIR=`pwd`
SAMPLE_INPUT_FILE=$DIR/tasks/ko_glue/boolq/samples/fewshot_samples.in.txt
SAMPLE_OUTPUT_FILE=$DIR/tasks/ko_glue/boolq/samples/fewshot_samples.out.txt

python /opt/conda/lib/python3.8/site-packages/torch/distributed/launch.py $DISTRIBUTED_ARGS tools/generate_samples_gpt.py \
       --tokenizer-type KoGPTTokenizer \
       --tokenizer-file $TOK_PATH \
       --tensor-model-parallel-size $TENSOR_MP_SIZE \
       --pipeline-model-parallel-size $PIPELINE_MP_SIZE \
       --num-layers 36 \
       --hidden-size 4096 \
       --num-attention-heads 32 \
       --micro-batch-size 1 \
       --out-seq-length 512  \
       --seq-length 1024 \
       --max-position-embeddings 2048 \
       --load $CHECKPOINT_PATH \
       --temperature 1.0 \
       --sample-input-file $SAMPLE_INPUT_FILE \
       --sample-output-file $SAMPLE_OUTPUT_FILE \
       --multiline-sample \
       --top_p 0.9 \
       --fp16 \
       --recompute
