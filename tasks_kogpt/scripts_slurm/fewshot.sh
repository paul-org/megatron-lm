#!/bin/bash
TASK_TYPE="fewshot"
MODEL_SIZE=$1
DATA_VERSION=$2
TASK=$3
JOB_GROUP=$4 # if $JOB_GROUP is empty, set to current date
MODEL_FULL_NAME="gpt3_${MODEL_SIZE}_${DATA_VERSION}"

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
    FEWSHOT_K_LIST=$(echo $FEWSHOT_K_LIST | xargs)
}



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

CPUS_PER_TASK=$((128 / $GPUS_PER_NODE))
if [ "$TASK" == "" ] || [ "$TASK" == "all" ]; then
    while true; do
        read -p "Do you want to run all tasks? (y/n) " yn
        case $yn in
        [Yy]*) break ;;
        [Nn]*) exit ;;
        *) echo "Please answer yes or no." ;;
        esac
    done

    for TASK in $FEWSHOT_TASKS; do
        fewshot_k_list $TASK
        for FEWSHOT_K in $FEWSHOT_K_LIST; do
            JOB_NAME="${FEWSHOT_K}shot-${TASK}-${MODEL_FULL_NAME}"
            run_cmd="sbatch --job-name $JOB_NAME --nodes=$EVAL_NNODES --gpus-per-node=$EVAL_GPUS_PER_NODE --ntasks-per-node=$EVAL_GPUS_PER_NODE --cpus-per-task=$CPUS_PER_TASK $PWD/tasks_kogpt/scripts_slurm/_fewshot.sh $MODEL_SIZE $DATA_VERSION $TASK $FEWSHOT_K $JOB_GROUP ${@:5}"
            echo $run_cmd
            $run_cmd
            wait
        done
    done
else
    fewshot_k_list $TASK
    for FEWSHOT_K in $FEWSHOT_K_LIST; do
        JOB_NAME="${FEWSHOT_K}shot-${TASK}-${MODEL_FULL_NAME}"
        run_cmd="sbatch --job-name $JOB_NAME --nodes=$EVAL_NNODES --gpus-per-node=$EVAL_GPUS_PER_NODE --ntasks-per-node=$EVAL_GPUS_PER_NODE --cpus-per-task=$CPUS_PER_TASK $PWD/tasks_kogpt/scripts_slurm/_fewshot.sh $MODEL_SIZE $DATA_VERSION $TASK $FEWSHOT_K $JOB_GROUP ${@:5}"
        echo $run_cmd
        $run_cmd
        wait
    done
fi
