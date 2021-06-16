MODEL_SIZE=$1
TASK=$2
TASK_LIST="cola kobest_boolq kobest_nsmc kornli korsts nsmc paws qpairs"

if [ -f tasks_kogpt/_args_gpt3_${MODEL_SIZE}.sh ]
then
    source tasks_kogpt/_args_gpt3_${MODEL_SIZE}.sh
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
