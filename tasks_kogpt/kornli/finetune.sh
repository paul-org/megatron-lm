#!/bin/bash

source "examples_kogpt/_args_gpt2_345M_2.2.sh"

TASK="kornli"
TRAIN_DATA="../subtask-dataset/kornli/raw/multinli.train.ko.tsv"
VALID_DATA="../subtask-dataset/kornli/raw/xnli.test.ko.tsv"
CHECKPOINT_PATH=checkpoints/$TASK

python -m torch.distributed.launch $DISTRIBUTED_ARGS tasks_kogpt/main.py \
    --task $TASK \
    --finetune \
    --epochs 5 \
    --train-data $TRAIN_DATA \
    --valid-data $VALID_DATA \
    --save $CHECKPOINT_PATH \
    --tensorboard-dir $CHECKPOINT_PATH \
    $MODEL_ARGS $LEARNING_RATE_ARGS $REGULARIZATION_ARGS $LOGGING_ARGS
