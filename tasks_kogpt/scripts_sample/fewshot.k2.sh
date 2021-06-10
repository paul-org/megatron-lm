#!/bin/bash
MODEL_SIZE=$1
TASK=$2
PWD=`pwd`

source "$PWD/tasks_kogpt/_args_gpt3.sh"
exit_code=$?
if [ $exit_code -ne 0 ]
then
    exit $exit_code
fi

FEWSHOT_K="2"
MICRO_BATCH_SIZE="120"
if [ "$TASK" == "" ]
then
    for TASK in $TASK_LIST
    do
        echo
        echo "MODEL_SIZE: $MODEL_SIZE, TASK: $TASK"
        VALID_DATA="$PWD/../subtask-dataset/$TASK/sample/test.k$FEWSHOT_K.jsonl"
        VALID_PREDICT_FILE="$PWD/tasks_kogpt/result/$TASK/sample/fewshot.k$FEWSHOT_K.predict.jsonl"
        python -m torch.distributed.launch $DISTRIBUTED_ARGS tasks_kogpt/main.py \
            --task $TASK \
            --fewshot \
            --fewshot-k $FEWSHOT_K \
            --valid-data $VALID_DATA \
            --valid-predict-file $VALID_PREDICT_FILE \
            --valid-metric-file $VALID_METRIC_FILE \
            --micro-batch-size $MICRO_BATCH_SIZE \
            $MODEL_ARGS $LEARNING_RATE_ARGS $REGULARIZATION_ARGS $LOGGING_ARGS
    done
else
    echo
    echo "MODEL_SIZE: $MODEL_SIZE, TASK: $TASK"
    VALID_DATA="$PWD/../subtask-dataset/$TASK/sample/test.k$FEWSHOT_K.jsonl"
    VALID_PREDICT_FILE="$PWD/tasks_kogpt/result/$TASK/sample/fewshot.k$FEWSHOT_K.predict.jsonl"
    python -m torch.distributed.launch $DISTRIBUTED_ARGS tasks_kogpt/main.py \
            --task $TASK \
            --fewshot \
            --fewshot-k $FEWSHOT_K \
            --valid-data $VALID_DATA \
            --valid-predict-file $VALID_PREDICT_FILE \
            --valid-metric-file $VALID_METRIC_FILE \
            --micro-batch-size $MICRO_BATCH_SIZE \
            $MODEL_ARGS $LEARNING_RATE_ARGS $REGULARIZATION_ARGS $LOGGING_ARGS
fi
