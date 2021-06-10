MODEL_SIZE=$1
TASK=$2
# TASK_LIST="cola kobest_boolq kobest_nsmc kornli korsts nsmc paws qpairs sk_marketing_mms"
TASK_LIST="cola kobest_boolq kobest_nsmc kornli korsts nsmc qpairs"

if [ "125M" == "$MODEL_SIZE" ]
then
    source tasks_kogpt/_args_gpt3_125M.sh
elif [ "1B" == "$MODEL_SIZE" ]
then
    source tasks_kogpt/_args_gpt3_1B.sh
elif [ "8B" == "$MODEL_SIZE" ]
then
    source tasks_kogpt/_args_gpt3_8B.sh
else
    echo "[Usage]"
    echo "$0 <model> <task>"
    echo " <model>: one of '125M 1B 8B'"
    echo " <task> : one of '$TASK_LIST'"
    echo "          run all tasks if <task> is empty"
    echo
    echo "[Examples]"
    echo "$0 125M"
    echo "$0 1B"
    echo "$0 8B"
    echo "$0 125M kobest_boolq"
    echo "$0 1B kobest_nsmc"
    return 1
fi

return 0
