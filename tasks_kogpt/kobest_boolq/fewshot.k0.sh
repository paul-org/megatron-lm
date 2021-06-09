#!/bin/bash

source "examples_kogpt/_args_gpt2_345M_2.2.sh"

TASK="kobest_boolq"
FEWSHOT_K=0
VALID_DATA="../subtask-dataset/$TASK/sample/test.k$FEWSHOT_K.jsonl"
VALID_PREDICT_FILE="tasks_kogpt/result/$TASK/fewshot.k$FEWSHOT_K.predict.jsonl"

python -m torch.distributed.launch $DISTRIBUTED_ARGS tasks_kogpt/main.py \
    --task $TASK \
    --fewshot \
    --fewshot-k $FEWSHOT_K \
    --valid-data $VALID_DATA \
    --valid-predict-file $VALID_PREDICT_FILE \
    --valid-metric-file $VALID_METRIC_FILE \
    $MODEL_ARGS $LEARNING_RATE_ARGS $REGULARIZATION_ARGS $LOGGING_ARGS
