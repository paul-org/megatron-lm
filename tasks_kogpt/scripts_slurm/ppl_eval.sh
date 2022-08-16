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

if [ "$TASK" == "" ] || [ "$TASK" == "all" ]; then
    for CORPUS in /t1data/project/dataset/${PPL_DATA_VERSION}/BIN/test/*idx ; do
        TASK=`basename $CORPUS`
        sbatch --job-name=ppl_eval-${TASK%.*} -N $EVAL_NNODES --gpus-per-node=$EVAL_GPUS_PER_NODE --ntasks-per-node=$EVAL_GPUS_PER_NODE $PWD/tasks_kogpt/scripts_slurm/_ppl_eval.sh $MODEL_SIZE $DATA_VERSION ${CORPUS%.*}
    done
else
    CORPUS=/t1data/project/dataset/${PPL_DATA_VERSION}/BIN/test/${TASK}.idx
    sbatch --job-name=ppl_eval-$TASK -N $EVAL_NNODES --gpus-per-node=$EVAL_GPUS_PER_NODE --ntasks-per-node=$EVAL_GPUS_PER_NODE $PWD/tasks_kogpt/scripts_slurm/_ppl_eval.sh $MODEL_SIZE $DATA_VERSION ${CORPUS%.*}
fi
