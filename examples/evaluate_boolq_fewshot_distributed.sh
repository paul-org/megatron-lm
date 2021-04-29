#!/bin/bash

# fix below paths
PRETRAINED_CHECKPOINT=checkpoint/gpt2_1B_test_metalearn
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

# fix below paths
DIR=`pwd`
VALID_DATA="../subtask-dataset/glue/Test_BoolQ.tsv"
TOK_PATH=tokenizer/kogpt2.5.0_tokenizer-51200.json
PRETRAINED_CHECKPOINT=checkpoints/gpt3_8B_2.5
SAMPLE_INPUT_FILE=$DIR/tasks/ko_glue/boolq/samples/fewshot_samples.in.txt

python -m torch.distributed.launch $DISTRIBUTED_ARGS tasks/main.py \
    --task boolq-fewshot \
    --seed 1234 \
    --fewshot-k 3 \
    --sample-input-file $SAMPLE_INPUT_FILE \
    --valid-data $VALID_DATA \
    --tokenizer-type KoGPTTokenizer \
    --tokenizer-file $TOK_MODEL \
    --pretrained-checkpoint $PRETRAINED_CHECKPOINT \
    --tensor-model-parallel-size $MP_SIZE \
    --pipeline-model-parallel-size $PIPE_SIZE \
    --num-layers 24 \
    --hidden-size 1920 \
    --num-attention-heads 16 \
    --seq-length 1024 \
    --max-position-embeddings 1024 \
    --micro-batch-size 1 \
    --checkpoint-activations \
    --log-interval 10 \
    --fp16 \
    --epochs 0 \
    --load outputs \
    --pad-mask-loss
