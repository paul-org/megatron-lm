#!/bin/bash

source "tasks_kogpt/_args_gpt3_125M.sh"

TASK="dacon_sum"
CHECKPOINT_PATH=checkpoints/dacon_sum
TRAIN_DATA="../subtask-dataset/dacon_sum/raw/summary_train.jsonl"
VALID_DATA="../subtask-dataset/dacon_sum/raw/summary_test.jsonl"
CHECKPOINT_PATH=checkpoints/$TASK

python -m torch.distributed.launch $DISTRIBUTED_ARGS tasks_kogpt/main.py \
    --task $TASK \
    --micro-batch-size 10 \
    --finetune \
    --epochs 5 \
    --train-data $TRAIN_DATA \
    --valid-data $VALID_DATA \
    --save $CHECKPOINT_PATH \
    --tensorboard-dir $CHECKPOINT_PATH \
    $MODEL_ARGS $PARALLEL_ARGS $FINETUNE_LEARNING_RATE_ARGS $REGULARIZATION_ARGS $LOGGING_ARGS
