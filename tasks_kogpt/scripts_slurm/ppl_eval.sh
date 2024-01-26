#!/bin/bash
# Please run this script at the project root
TASK_TYPE="ppl"
MODEL_SIZE=$1
DATA_VERSION=$2
CORPUS=$3
PPL_DATA_VERSION=$DATA_VERSION
if [ ! -z "$4" ] ; then
    PPL_DATA_VERSION=$4
fi

source "$PWD/tasks_kogpt/_args_gpt3.sh"
exit_code=$?
if [ $exit_code -ne 0 ]; then
    exit $exit_code
fi

if [ "$CORPUS" == "" ] || [ "$CORPUS" == "all" ]; then
    for TEST_CORPUS_PATH in /t1data/project/dataset/${PPL_DATA_VERSION}/BIN/test/*idx ; do
        CORPUS=`basename $TEST_CORPUS_PATH`
        sbatch --job-name=ppl_eval-${CORPUS%.*} -N $EVAL_NNODES --gpus-per-node=$EVAL_GPUS_PER_NODE --ntasks-per-node=$EVAL_GPUS_PER_NODE $PWD/tasks_kogpt/scripts_slurm/_ppl_eval.sh $MODEL_SIZE $DATA_VERSION ${TEST_CORPUS_PATH%.*}
    done
else
    TEST_CORPUS_PATH=/t1data/project/dataset/${PPL_DATA_VERSION}/BIN/test/${CORPUS}.idx
    sbatch --job-name=ppl_eval-$CORPUS -N $EVAL_NNODES --gpus-per-node=$EVAL_GPUS_PER_NODE --ntasks-per-node=$EVAL_GPUS_PER_NODE $PWD/tasks_kogpt/scripts_slurm/_ppl_eval.sh $MODEL_SIZE $DATA_VERSION ${TEST_CORPUS_PATH%.*}
fi
