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
VALID_DATA="../subtask-dataset/glue/Test_BoolQ.tsv"
TOK_PATH=tokenizer/kogpt2.5.0_tokenizer-51200.json
PRETRAINED_CHECKPOINT=checkpoints/gpt3_8B_2.5

python -m torch.distributed.launch $DISTRIBUTED_ARGS tasks/main.py \
    --task boolq-fewshot \
    --seed 1234 \
    --fewshot-k 3 \
    --sample-output-file tasks/ko_glue/boolq/fewshot/fewshot_samples.txt \
    --valid-data $VALID_DATA \
    --tokenizer-type KoGPTTokenizer \
    --tokenizer-file $TOK_PATH \
    --epochs 0 \
    --pretrained-checkpoint $PRETRAINED_CHECKPOINT \
    --tensor-model-parallel-size $TENSOR_MP_SIZE \
    --pipeline-model-parallel-size $PIPELINE_MP_SIZE \
    --num-layers 36 \
    --hidden-size 4096 \
    --num-attention-heads 32 \
    --micro-batch-size 16 \
    --checkpoint-activations \
    --seq-length 1024 \
    --max-position-embeddings 2048 \
    --log-interval 10 \
    --fp16 \
    --load outputs \
    --pad-mask-loss \
    --scaled-upper-triang-masked-softmax-fusion true
