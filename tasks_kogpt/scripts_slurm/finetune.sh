#!/bin/bash
TASK_TYPE="finetune"
MODEL_SIZE=$1
DATA_VERSION=$2
TASK=$3
JOB_GROUP=$4 # if $JOB_GROUP is empty, set it as current date
SAVE_LAST_EPOCH_ONLY=$5  # if $SAVE_LAST_EPOCH_ONLY is set, save last checkpoint only
MODEL_FULL_NAME="gpt3_${MODEL_SIZE}_${DATA_VERSION}"

source "$PWD/tasks_kogpt/_args_gpt3.sh"
exit_code=$?
if [ $exit_code -ne 0 ]; then
    exit $exit_code
fi

if [ "$JOB_GROUP" == "" ]; then
    JOB_GROUP=$(date +"%Y-%m-%d")
fi

CPUS_PER_TASK=16
if [ "$TASK" == "" ] || [ "$TASK" == "all" ]; then
    while true; do
        read -p "Do you want to run all tasks? (y/n) " yn
        case $yn in
        [Yy]*) break ;;
        [Nn]*) exit ;;
        *) echo "Please answer yes or no." ;;
        esac
    done

    for TASK in $FINETUNE_TASKS; do
        for SEED in $SEED_LIST; do
            JOB_NAME="finetune-${TASK}-${MODEL_FULL_NAME}"
            run_cmd="sbatch --job-name $JOB_NAME --nodes $NNODES --gpus-per-node $GPUS_PER_NODE --ntasks-per-node $GPUS_PER_NODE --cpus-per-task $CPUS_PER_TASK $PWD/tasks_kogpt/scripts_slurm/_finetune.sh $MODEL_SIZE $DATA_VERSION $TASK $EPOCHS $SEED $JOB_GROUP $SAVE_LAST_EPOCH_ONLY ${@:6}"
            echo $run_cmd
            $run_cmd
            wait
        done
    done
else
    for SEED in $SEED_LIST; do
        JOB_NAME="finetune-${TASK}-${MODEL_FULL_NAME}"
        run_cmd="sbatch --job-name $JOB_NAME --nodes $NNODES --gpus-per-node $GPUS_PER_NODE --ntasks-per-node $GPUS_PER_NODE --cpus-per-task $CPUS_PER_TASK $PWD/tasks_kogpt/scripts_slurm/_finetune.sh $MODEL_SIZE $DATA_VERSION $TASK $EPOCHS $SEED $JOB_GROUP $SAVE_LAST_EPOCH_ONLY ${@:6}"
        echo $run_cmd
        $run_cmd
        wait
    done
fi
