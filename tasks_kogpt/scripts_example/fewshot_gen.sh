#!/bin/bash
TASK_TYPE="fewshot_gen"
source "$PWD/tasks_kogpt/_args_gpt3.sh"
exit_code=$?
if [ $exit_code -ne 0 ]; then
    exit $exit_code
fi

function fewshot_k_list() {
    _TASK=$1
    if [ ! -d "../subtask-dataset/$_TASK/fewshot" ]; then
        echo "'../subtask-dataset/$_TASK/fewshot' DOES NOT exists."
        exit $exit_code
    fi

    FEWSHOT_K_LIST=""
    for f in ../subtask-dataset/$_TASK/fewshot/test.k*.jsonl; do
        IFS="/."
        set -- ${f%.*}
        FEWSHOT_K_LIST="$FEWSHOT_K_LIST $(echo $f | cut -d' ' -f8 | cut -c2-)"
        IFS=" "
    done
    FEWSHOT_K_LIST=$(echo $FEWSHOT_K_LIST | awk '{print $NF}')  # last fewshot_k
    FEWSHOT_K_LIST=$(echo $FEWSHOT_K_LIST | xargs)
}

MICRO_BATCH_SIZE="1" # overwrite this variable in _args_gpt3_xxx.sh
if [ "$TASK" == "" ]; then
    for TASK in $FEWSHOT_GEN_TASKS; do
        fewshot_k_list $TASK
        for FEWSHOT_K in $FEWSHOT_K_LIST; do
            echo
            echo "MODEL_SIZE: $MODEL_SIZE, TASK: $TASK, FEWSHOT_K: $FEWSHOT_K"
            VALID_DATA="$PWD/../subtask-dataset/$TASK/fewshot/test.k$FEWSHOT_K.jsonl"
            GENERATION_RESULT_FILE="$PWD/tasks_kogpt/result/example/$TASK/fewshot.k$FEWSHOT_K.generation.result.txt"
            VALID_METRIC_FILE="$PWD/tasks_kogpt/result/example/$TASK/$MODEL_SIZE.$DATA_VERSION.tsv"
            python -m torch.distributed.launch $DISTRIBUTED_ARGS tasks_kogpt/main.py \
                --task $TASK \
                --fewshot \
                --fewshot-k $FEWSHOT_K \
                --examples-data \
                --valid-data $VALID_DATA \
                --sample-output-file $GENERATION_RESULT_FILE \
                --valid-metric-file $VALID_METRIC_FILE \
                --micro-batch-size $MICRO_BATCH_SIZE \
                --gen-based-eval \
                $MODEL_ARGS $EVAL_ARGS $REGULARIZATION_ARGS $LOGGING_ARGS
            exit_code=$?
            if [ $exit_code -ne 0 ]; then
                exit $exit_code
            fi
        done
    done
else
    fewshot_k_list $TASK
    for FEWSHOT_K in $FEWSHOT_K_LIST; do
        echo
        echo "MODEL_SIZE: $MODEL_SIZE, TASK: $TASK, FEWSHOT_K: $FEWSHOT_K"
        VALID_DATA="$PWD/../subtask-dataset/$TASK/fewshot/test.k$FEWSHOT_K.jsonl"
        GENERATION_RESULT_FILE="$PWD/tasks_kogpt/result/example/$TASK/fewshot.k$FEWSHOT_K.generation.result.txt"
        VALID_METRIC_FILE="$PWD/tasks_kogpt/result/example/$TASK/$MODEL_SIZE.$DATA_VERSION.tsv"
        python -m torch.distributed.launch $DISTRIBUTED_ARGS tasks_kogpt/main.py \
            --task $TASK \
            --fewshot \
            --fewshot-k $FEWSHOT_K \
            --examples-data \
            --valid-data $VALID_DATA \
            --sample-output-file $GENERATION_RESULT_FILE \
            --valid-metric-file $VALID_METRIC_FILE \
            --micro-batch-size $MICRO_BATCH_SIZE \
            --gen-based-eval \
           $MODEL_ARGS $EVAL_ARGS $REGULARIZATION_ARGS $LOGGING_ARGS
        exit_code=$?
        if [ $exit_code -ne 0 ]; then
            exit $exit_code
        fi
    done
fi
