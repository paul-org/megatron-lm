#!/bin/bash
TASK_TYPE="fewshot"
MODEL_SIZE=$1
DATA_VERSION=$2
TASK=$3
FEWSHOT_K_LIST=$4 # if $FEWSHOT_K_LIST is empty, set to all
JOB_GROUP=$5 # if $JOB_GROUP is empty, set to current date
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

if [ -z "$FEWSHOT_K_LIST" ]; then
    fewshot_k_list $TASK
fi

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

    for TASK in $FEWSHOT_TASKS; do
        for FEWSHOT_K in $FEWSHOT_K_LIST; do
            JOB_NAME="${FEWSHOT_K}shot-${TASK}-${MODEL_FULL_NAME}"
            run_cmd="sbatch --job-name $JOB_NAME --nodes=$EVAL_NNODES --gpus-per-node=$EVAL_GPUS_PER_NODE --ntasks-per-node=$EVAL_GPUS_PER_NODE --cpus-per-task=$CPUS_PER_TASK $PWD/tasks_kogpt/scripts_slurm/_fewshot.sh $MODEL_SIZE $DATA_VERSION $TASK $FEWSHOT_K $JOB_GROUP ${@:6}"
            echo $run_cmd
            $run_cmd
            wait
        done
    done
else
    for FEWSHOT_K in $FEWSHOT_K_LIST; do
        JOB_NAME="${FEWSHOT_K}shot-${TASK}-${MODEL_FULL_NAME}"
        run_cmd="sbatch --job-name $JOB_NAME --nodes=$EVAL_NNODES --gpus-per-node=$EVAL_GPUS_PER_NODE --ntasks-per-node=$EVAL_GPUS_PER_NODE --cpus-per-task=$CPUS_PER_TASK $PWD/tasks_kogpt/scripts_slurm/_fewshot.sh $MODEL_SIZE $DATA_VERSION $TASK $FEWSHOT_K $JOB_GROUP ${@:6}"
        echo $run_cmd
        $run_cmd
        wait
    done
fi
