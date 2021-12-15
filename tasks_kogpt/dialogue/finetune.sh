#!/bin/bash

source "tasks_kogpt/_args_gpt3_125M.sh"

TASK="dialogue"
CHECKPOINT_PATH=checkpoints/dialogue
TRAIN_DATA="../subtask-dataset/dialogue/train.jsonl"
VALID_DATA="../subtask-dataset/dialogue/test.jsonl"
CHECKPOINT_PATH=checkpoints/$TASK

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
