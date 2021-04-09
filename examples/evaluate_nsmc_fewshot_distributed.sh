#!/bin/bash

# fix below paths
PRETRAINED_CHECKPOINT=checkpoint/7.5B.gbs.512.actual_train_old_data_west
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

TRAIN_DATA="subtask-dataset/nsmc/ratings_train.txt"
VALID_DATA="subtask-dataset/nsmc/ratings_test_500.txt"

python -m pip install tokenizers

python -m torch.distributed.launch $DISTRIBUTED_ARGS tasks/main.py \
    --task nsmc-fewshot \
    --seed 1234 \
    --fewshot-k 5 \
    --valid-data $VALID_DATA \
    --sample-output-file tasks/nsmc/fewshot/fewshot_samples.txt \
    --tokenizer-type KoGPTTokenizer \
    --tokenizer-file $TOK_MODEL \
    --pretrained-checkpoint $PRETRAINED_CHECKPOINT \
    --tensor-model-parallel-size $MP_SIZE \
    --pipeline-model-parallel-size $PIPE_SIZE \
    --num-layers 36\
    --hidden-size 4096 \
    --num-attention-heads 32 \
    --seq-length 1024 \
    --max-position-embeddings 2048 \
    --micro-batch-size 16 \
    --checkpoint-activations \
    --log-interval 10 \
    --fp16 \
    --epochs 0 \
    --load outputs \
    --pad-mask-loss \
    --scaled-upper-triang-masked-softmax-fusion true
