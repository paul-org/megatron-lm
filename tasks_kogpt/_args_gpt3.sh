MODEL_SIZE=$1
DATA_VERSION=$2
TASK=$3
echo "MODEL_SIZE: $MODEL_SIZE"
echo "DATA_VERSION: $DATA_VERSION"
echo "TASK: $TASK"
echo

# common variables
export CUDA_DEVICE_MAX_CONNECTIONS=1

# all tasks
FINETUNE_TASKS="cola klue_mrc klue_nli klue_re klue_sts klue_ynat kobest_boolq kobest_copa kobest_hellaswag kobest_sentineg kobest_wic paws qpairs sft korquad mmlu"
FEWSHOT_TASKS="cola klue_nli klue_re klue_sts klue_ynat kobest_boolq kobest_copa kobest_hellaswag kobest_sentineg kobest_wic korsts mmlu paws qpairs"
FEWSHOT_GEN_TASKS="kobest_boolq kobest_nsmc kobest_sentineg kobest_wic"

DATA_VERSION_LIST="2021.6.23 2021.6.28 2021.7.23 2021.8.6 2021.11.18 2022.1.26 2022.3.2 2022.7.29 2022.10.06 2022.12.15"
# SEED_LIST="3 7 11 13 17"
SEED_LIST="42"

if [[ "nsmc kobest_nsmc" == *"$TASK"* ]]; then
    EPOCHS="5"
elif [[ "kornli" == *"$TASK"* ]]; then
    EPOCHS="2"
elif [[ "sft" == *"$TASK"* ]]; then
    EPOCHS="3"
elif [[ "korquad" == *"$TASK"* ]]; then
    EPOCHS="3"
elif [[ "mmlu" == *"$TASK"* ]]; then
    EPOCHS="3"
else
    EPOCHS="10"
fi

mkdir -p $PWD/tasks_kogpt/logs
mkdir -p $PWD/tasks_kogpt/result

ARGUMENT_INVALID=""
if [ "$MODEL_SIZE" == "" ]; then
    ARGUMENT_INVALID="MODEL_SIZE is invalid. MODEL_SIZE: $MODEL_SIZE"
fi
if [ ! -f tasks_kogpt/_args_gpt3_${MODEL_SIZE}.sh ]; then
    ARGUMENT_INVALID="MODEL_SIZE is invalid. 'tasks_kogpt/_args_gpt3_${MODEL_SIZE}.sh' doesn't exist."
fi
if [ ! "$TASK" == "" ] && [ ! "$TASK" == "all" ]; then
    if [ "$TASK_TYPE" == "finetune" ]; then
        if [[ ! "$FINETUNE_TASKS" == *"$TASK"* ]]; then
            ARGUMENT_INVALID="TASK is invalid. choose one of '$FINETUNE_TASKS'"
        fi
    fi
    if [ "$TASK_TYPE" == "fewshot" ]; then
        if [[ ! "$FEWSHOT_TASKS" == *"$TASK"* ]] && [ ! "$TASK" == "all" ]; then
            ARGUMENT_INVALID="TASK is invalid. choose one of '$FEWSHOT_TASKS'"
        fi
    fi
    if [ "$TASK_TYPE" == "fewshot_gen" ]; then
        if [[ ! "$FEWSHOT_GEN_TASKS" == *"$TASK"* ]]; then
            ARGUMENT_INVALID="TASK is invalid. choose one of '$FEWSHOT_GEN_TASKS'"
        fi
    fi
fi


if [ -z "$ARGUMENT_INVALID" ]; then
    source tasks_kogpt/_args_gpt3_${MODEL_SIZE}.sh
else
    echo $ARGUMENT_INVALID
    echo

    MODEL_SIZE_LIST=""
    for f in tasks_kogpt/_args_gpt3_*; do
        IFS="_"
        set -- ${f%.*}
        MODEL_SIZE_LIST="$MODEL_SIZE_LIST $5"
        IFS=" "
    done
    MODEL_SIZE_LIST=$(echo $MODEL_SIZE_LIST | xargs)

    echo "[Usage]"
    echo "$0 <model_size> <data_version> <task>"
    echo " <model_size>: one of '$MODEL_SIZE_LIST'"
    echo " <task> : if you want to finetune, one of '$FINETUNE_TASKS'"
    echo "          if you want to fewshot, one of '$FEWSHOT_TASKS'"
    echo
    echo "[Examples]"
    for MODEL_SIZE in $MODEL_SIZE_LIST; do
        PRETRAINED_CHECKPOINT="$PWD/checkpoints/gpt3_${MODEL_SIZE}_${DATA_VERSION}"
        if [ -d $PRETRAINED_CHECKPOINT ]; then
            echo "$0 $MODEL_SIZE $DATA_VERSION kobest_copa"
        fi
    done
    return 1
fi

return 0
