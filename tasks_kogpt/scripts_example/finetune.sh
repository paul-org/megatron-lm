#!/bin/bash
TASK_TYPE="finetune"
source "$PWD/tasks_kogpt/_args_gpt3.sh"
exit_code=$?
if [ $exit_code -ne 0 ]; then
    exit $exit_code
fi

EPOCHS="1"
MICRO_BATCH_SIZE="4" # overwrite this variable in _args_gpt3_xxx.sh
if [ "$TASK" == "" ]; then
    for TASK in $FINETUNE_TASKS; do
        echo
        echo "MODEL_SIZE: $MODEL_SIZE, TASK: $TASK, EPOCHS: $EPOCHS"
        TRAIN_DATA="$PWD/../subtask-dataset/$TASK/finetune/train.jsonl"
        VALID_DATA="$PWD/../subtask-dataset/$TASK/finetune/test.jsonl"
        VALID_PREDICT_FILE="$PWD/tasks_kogpt/result/example/$TASK/$MODEL_SIZE.$DATA_VERSION.finetune.e$EPOCHS.predict.jsonl"
        VALID_METRIC_FILE="$PWD/tasks_kogpt/result/example/$TASK/$MODEL_SIZE.$DATA_VERSION.tsv"
        CHECKPOINT_PATH="$PWD/checkpoints/$TASK"
        python -m torch.distributed.launch $DISTRIBUTED_ARGS tasks_kogpt/main.py \
            --task $TASK \
            --finetune \
            --epochs $EPOCHS \
            --examples-data \
            --train-data $TRAIN_DATA \
            --valid-data $VALID_DATA \
            --valid-predict-file $VALID_PREDICT_FILE \
            --valid-metric-file $VALID_METRIC_FILE \
            --save $CHECKPOINT_PATH \
            --tensorboard-dir $CHECKPOINT_PATH \
            --micro-batch-size $MICRO_BATCH_SIZE \
            --valid-micro-batch-size $VALID_MICRO_BATCH_SIZE \
            $MODEL_ARGS $PARALLEL_ARGS $FINETUNE_LEARNING_RATE_ARGS $REGULARIZATION_ARGS $LOGGING_ARGS
        exit_code=$?
        if [ $exit_code -ne 0 ]; then
            exit $exit_code
        fi
    done
else
    echo
    echo "MODEL_SIZE: $MODEL_SIZE, TASK: $TASK, EPOCHS: $EPOCHS"
    TRAIN_DATA="$PWD/../subtask-dataset/$TASK/finetune/train.jsonl"
    VALID_DATA="$PWD/../subtask-dataset/$TASK/finetune/test.jsonl"
    VALID_PREDICT_FILE="$PWD/tasks_kogpt/result/example/$TASK/$MODEL_SIZE.$DATA_VERSION.finetune.e$EPOCHS.predict.jsonl"
    VALID_METRIC_FILE="$PWD/tasks_kogpt/result/example/$TASK/$MODEL_SIZE.$DATA_VERSION.tsv"
    CHECKPOINT_PATH="$PWD/checkpoints/$TASK"
    python -m torch.distributed.launch $DISTRIBUTED_ARGS tasks_kogpt/main.py \
        --task $TASK \
        --finetune \
        --epochs $EPOCHS \
        --examples-data \
        --train-data $TRAIN_DATA \
        --valid-data $VALID_DATA \
        --valid-predict-file $VALID_PREDICT_FILE \
        --valid-metric-file $VALID_METRIC_FILE \
        --save $CHECKPOINT_PATH \
        --tensorboard-dir $CHECKPOINT_PATH \
        --micro-batch-size $MICRO_BATCH_SIZE \
        --valid-micro-batch-size $VALID_MICRO_BATCH_SIZE \
        $MODEL_ARGS $PARALLEL_ARGS $FINETUNE_LEARNING_RATE_ARGS $REGULARIZATION_ARGS $LOGGING_ARGS
fi
