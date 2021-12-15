#!/bin/bash

TASK="dialogue"
CHECKPOINT_PATH=checkpoints/${TASK}
source "tasks_kogpt/_args_gpt3_125M.sh"

TRAIN_DATA="../subtask-dataset/dialogue/train.jsonl"
VALID_DATA="../subtask-dataset/dialogue/test.jsonl"

python -m torch.distributed.launch $DISTRIBUTED_ARGS tasks_kogpt/main.py \
    --task $TASK \
    --micro-batch-size 16 \
    --finetune \
    --epochs 1 \
    --train-data $TRAIN_DATA \
    --valid-data $VALID_DATA \
    --save $CHECKPOINT_PATH \
    --tensorboard-dir $CHECKPOINT_PATH \
    $MODEL_ARGS $FINETUNE_LEARNING_RATE_ARGS $REGULARIZATION_ARGS $LOGGING_ARGS

# MODEL_ARGS="--seed 1234 \
#     --save-interval 100000 \
#     --pretrained-checkpoint $CHECKPOINT_PATH \
#     --tensor-model-parallel-size $TP \
#     --pipeline-model-parallel-size $PP \
#     --tokenizer-type KoGPTTokenizer \
#     --tokenizer-file $PWD/tokenizer/kogpt2.5.0_tokenizer-51200.json \
#     --num-layers 12 \
#     --hidden-size 768 \
#     --num-attention-heads 12 \
#     --seq-length 1024 \
#     --max-position-embeddings 1024 \
#     --no-load-optim \
#     --no-load-rng \
#     --fp16"

# python -m torch.distributed.launch $DISTRIBUTED_ARGS tasks_kogpt/main.py \
#     --task $TASK \
#     --micro-batch-size 16 \
#     --finetune \
#     --epochs 0 \
#     --train-data $TRAIN_DATA \
#     --valid-data $VALID_DATA \
#     --save $CHECKPOINT_PATH \
#     --tensorboard-dir $CHECKPOINT_PATH \
#     $MODEL_ARGS $FINETUNE_LEARNING_RATE_ARGS $REGULARIZATION_ARGS $LOGGING_ARGS
