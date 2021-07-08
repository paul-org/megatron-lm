MODEL_SIZE=$1
TASK=$2
PWD=$(pwd)
DATA_VERSION="0.1.6"

FINETUNE_TASKS="cola kobest_boolq kobest_copa kobest_nsmc kobest_sau kornli korsts nsmc paws qpairs"
FEWSHOT_TASKS="cola kobest_boolq kobest_copa kobest_hellaswag kobest_nsmc kornli korsts nsmc paws qpairs"
FEWSHOT_GEN_TASKS="cola kobest_boolq kobest_nsmc kornli korsts nsmc paws qpairs"

mkdir -p $PWD/tasks_kogpt/logs
mkdir -p $PWD/tasks_kogpt/result

if [ -f tasks_kogpt/_args_gpt3_${MODEL_SIZE}.sh ]; then
    source tasks_kogpt/_args_gpt3_${MODEL_SIZE}.sh
else
    MODEL_SIZE_LIST=""
    for f in tasks_kogpt/_args_gpt3_*; do
        IFS="_"
        set -- ${f%.*}
        MODEL_SIZE_LIST="$MODEL_SIZE_LIST $5"
        IFS=" "
    done
    MODEL_SIZE_LIST=$(echo $MODEL_SIZE_LIST | xargs)
    echo "[Usage]"
    echo "$0 <model> <task>"
    echo " <model>: one of '$MODEL_SIZE_LIST'"
    echo " <task> : if you want to finetune, one of '$FINETUNE_TASKS'"
    echo "          if you want to fewshot, one of '$FEWSHOT_TASKS'"
    echo "          run all tasks if <task> is empty"
    echo
    echo "[Examples]"
    for MODEL_SIZE in $MODEL_SIZE_LIST; do
        echo "$0 $MODEL_SIZE"
        echo "$0 $MODEL_SIZE kobest_boolq"
    done
    return 1
fi

return 0
