#!/bin/bash
source "tasks_kogpt/_args_gpt3.sh"
exit_code=$?
if [ $exit_code -ne 0 ]; then
    exit $exit_code
fi

TASK="kobest_boolq"
EPOCHS="10"
TRAIN_DATA="$PWD/../subtask-dataset/$TASK/sample/train.jsonl"
VALID_DATA="$PWD/../subtask-dataset/$TASK/sample/test.jsonl"
VALID_PREDICT_FILE="$PWD/tasks_kogpt/result/$TASK/sample/finetune.e$EPOCHS.predict.jsonl"
CHECKPOINT_PATH="$PWD/checkpoints/sample/$TASK"
MICRO_BATCH_SIZE="4"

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
    --micro-batch-size $MICRO_BATCH_SIZE \
    $MODEL_ARGS $LEARNING_RATE_ARGS $REGULARIZATION_ARGS $LOGGING_ARGS
