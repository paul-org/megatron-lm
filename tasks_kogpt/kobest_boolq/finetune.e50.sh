#!/bin/bash

source "examples_kogpt/_args_gpt2_345M_2.2.sh"

TASK="kobest_boolq"
EPOCHS=50
TRAIN_DATA="../subtask-dataset/$TASK/sample/train.jsonl"
VALID_DATA="../subtask-dataset/$TASK/sample/test.jsonl"
VALID_PREDICT_FILE="tasks_kogpt/result/$TASK/finetune.e$EPOCHS.predict.jsonl"
CHECKPOINT_PATH="checkpoints/$TASK"

python -m torch.distributed.launch $DISTRIBUTED_ARGS tasks_kogpt/main.py \
    --task $TASK \
    --finetune \
    --epochs $EPOCHS \
    --train-data $TRAIN_DATA \
    --valid-data $VALID_DATA \
    --valid-predict-file $VALID_PREDICT_FILE \
    --valid-metric-file $VALID_METRIC_FILE \
    --save $CHECKPOINT_PATH \
    --tensorboard-dir $CHECKPOINT_PATH \
    $MODEL_ARGS $LEARNING_RATE_ARGS $REGULARIZATION_ARGS $LOGGING_ARGS
