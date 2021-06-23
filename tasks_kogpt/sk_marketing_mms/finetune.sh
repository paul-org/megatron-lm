#!/bin/bash

source "examples_kogpt/_args_gpt2_345M_2.2.sh"

TASK="sk_marketing_mms"
TRAIN_DATA="../subtask-dataset/sk-marketing-mms/raw/train.csv"
VALID_DATA="../subtask-dataset/sk-marketing-mms/raw/test.csv"
CHECKPOINT_PATH="checkpoints/$TASK"

python -m torch.distributed.launch $DISTRIBUTED_ARGS tasks_kogpt/main.py \
    --task $TASK \
    --finetune \
    --epochs 100 \
    --eod-mask-loss \
    --train-data $TRAIN_DATA \
    --valid-data $VALID_DATA \
    --save $CHECKPOINT_PATH \
    --tensorboard-dir $CHECKPOINT_PATH \
    $MODEL_ARGS $FINETUNE_LEARNING_RATE_ARGS $REGULARIZATION_ARGS $LOGGING_ARGS
