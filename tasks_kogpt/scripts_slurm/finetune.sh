#!/bin/bash
MODEL_SIZE=$1
DATA_VERSION=$2
TASK=$3
JOB_GROUP=$4 # if $JOB_GROUP is empty, set it as current date
SAVE_LAST_EPOCH_ONLY=$5  # if $SAVE_LAST_EPOCH_ONLY is set, save last checkpoint only
EPOCHS="10"

if [ -z "$DATA_VERSION" ]; then
    DATA_VERSION="2021.7.23"
fi

source "$PWD/tasks_kogpt/_args_gpt3.sh"
exit_code=$?
if [ $exit_code -ne 0 ]; then
    exit $exit_code
fi

if [ "$JOB_GROUP" == "" ]; then
    JOB_GROUP=$(date +"%Y-%m-%d")
fi

CPUS_PER_TASK=12  # Azure cyclecloud 96 CPUs / 8 tasks = 12 CPUs/task
if [ "$TASK" == "" ]; then
    while true; do
        read -p "Do you want to run all tasks? (y/n) " yn
        case $yn in
        [Yy]*) break ;;
        [Nn]*) exit ;;
        *) echo "Please answer yes or no." ;;
        esac
    done

    for TASK in $FINETUNE_TASKS; do
        sbatch -N $NNODES --gpus-per-node=$GPUS_PER_NODE --ntasks-per-node=$GPUS_PER_NODE --cpus-per-task=$CPUS_PER_TASK $PWD/tasks_kogpt/scripts_slurm/_finetune.sh $MODEL_SIZE $DATA_VERSION $TASK $EPOCHS $JOB_GROUP $SAVE_LAST_EPOCH_ONLY ${@:6}
    done
else

    sbatch -N $NNODES --gpus-per-node=$GPUS_PER_NODE --ntasks-per-node=$GPUS_PER_NODE --cpus-per-task=$CPUS_PER_TASK $PWD/tasks_kogpt/scripts_slurm/_finetune.sh $MODEL_SIZE $DATA_VERSION $TASK $EPOCHS $JOB_GROUP $SAVE_LAST_EPOCH_ONLY ${@:6}
fi
