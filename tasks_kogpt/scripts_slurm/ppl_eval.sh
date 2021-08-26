#!/bin/bash
# Please run this script at the project root

MODEL_SIZE=$1
DATA_VERSION=$2
PPL_DATA_VERSION=$DATA_VERSION
if [ ! -z "$3" ] ; then
    PPL_DATA_VERSION=$3
fi

CWD=$(pwd)

source "$CWD/tasks_kogpt/_args_gpt3.sh"
exit_code=$?
if [ $exit_code -ne 0 ]; then
    exit $exit_code
fi

for CORPUS in /t2slurm/dataset/${PPL_DATA_VERSION}/BIN/test/*idx ; do
    sbatch $CWD/tasks_kogpt/scripts_slurm/_ppl.gpus$EVAL_WORLD_SIZE.sh $MODEL_SIZE $DATA_VERSION ${CORPUS%.*}
done
