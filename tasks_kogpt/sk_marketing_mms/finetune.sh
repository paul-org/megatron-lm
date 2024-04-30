#!/bin/bash

source "tasks_kogpt/_args_gpt3_125M.sh"

TASK="sk_marketing_mms"
TRAIN_DATA="../subtask-dataset/sk_marketing_mms/raw/train.csv"
VALID_DATA="../subtask-dataset/sk_marketing_mms/raw/test.csv"
CHECKPOINT_PATH="checkpoints/$TASK"

python -m torch.distributed.launch $DISTRIBUTED_ARGS tasks_kogpt/main.py \
    --task $TASK \
    --micro-batch-size 100 \
    --finetune \
    --epochs 10 \
    --eod-mask-loss \
    --train-data $TRAIN_DATA \
    --valid-data $VALID_DATA \
    --save $CHECKPOINT_PATH \
    --tensorboard-dir $CHECKPOINT_PATH \
    $MODEL_ARGS $PARALLEL_ARGS $FINETUNE_LEARNING_RATE_ARGS $REGULARIZATION_ARGS $LOGGING_ARGS
