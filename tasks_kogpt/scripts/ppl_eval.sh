#!/bin/bash
# Please run this script at the project root

MODEL_SIZE=$1
DATA_VERSION=$2
TASK=$3
PPL_DATA_VERSION=$DATA_VERSION
if [ ! -z "$4" ] ; then
    PPL_DATA_VERSION=$4
fi

source "$PWD/tasks_kogpt/_args_gpt3.sh"
exit_code=$?
if [ $exit_code -ne 0 ]; then
    exit $exit_code
fi

#PPL Evaluation for all corpus
echo "=================="
echo "= PPL EVALUATION ="
echo "=================="
echo "MODEL_SIZE: $MODEL_SIZE, DATA_VERSION: $DATA_VERSION"
if [ "$TASK" == "" ] || [ "$TASK" == "all" ]; then
    for CORPUS in /t1data/project/dataset/${PPL_DATA_VERSION}/BIN/test/*idx ; do
        TASK=`basename $CORPUS`
        echo "PPL EVALUATION CORPUS : ${TASK%.*}"
        echo "PPL EVALUATION CORPUS PATH: $CORPUS"
        python -m torch.distributed.launch $EVAL_DISTRIBUTED_ARGS tasks_kogpt/main.py \
            --task ppl \
            --valid-data ${CORPUS%.*} \
            --data-impl mmap \
            --log-interval 5 \
            --micro-batch-size $MICRO_BATCH_SIZE \
            $EVAL_MODEL_ARGS
    done
else
    CORPUS=/t1data/project/dataset/${PPL_DATA_VERSION}/BIN/test/${TASK}
    echo "PPL EVALUATION TASK : $TASK"
    echo "PPL EVALUATION CORPUS PATH: $CORPUS"
    python -m torch.distributed.launch $EVAL_DISTRIBUTED_ARGS tasks_kogpt/main.py \
        --task ppl \
        --valid-data $CORPUS \
        --data-impl mmap \
        --log-interval 5 \
        --micro-batch-size $MICRO_BATCH_SIZE \
        $EVAL_MODEL_ARGS
fi
