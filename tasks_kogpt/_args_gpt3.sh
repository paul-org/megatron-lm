MODEL_SIZE=$1
TASK=$2

TASK_LIST=""
for f in tasks_kogpt/*/
do
    IFS="/";set -- ${f%.*}; TASK_LIST="$TASK_LIST $2"
done
TASK_LIST=`echo $TASK_LIST | sed "s/__pycache__//"`
TASK_LIST=`echo $TASK_LIST | sed "s/eval_utils//"`
TASK_LIST=`echo $TASK_LIST | sed "s/ppl//"`
TASK_LIST=`echo $TASK_LIST | sed "s/result//"`
TASK_LIST=`echo $TASK_LIST | sed "s/scripts//"`
TASK_LIST=`echo $TASK_LIST | sed "s/scripts_sample//"`
TASK_LIST=`echo $TASK_LIST | sed "s/scripts_slurm//"`
TASK_LIST=`echo $TASK_LIST | sed "s/scripts_slurm_all//"`
TASK_LIST=`echo $TASK_LIST | sed "s/utils//"`
TASK_LIST=`echo $TASK_LIST | sed "s/dacon_sum//"` # not implemented
TASK_LIST=`echo $TASK_LIST | sed "s/sk_marketing_mms//"` # not implemented
TASK_LIST=`echo $TASK_LIST| xargs`

MODEL_SIZE_LIST=""
for f in tasks_kogpt/_args_gpt3_*
do
    IFS="_";set -- ${f%.*}; MODEL_SIZE_LIST="$MODEL_SIZE_LIST $5"
done
MODEL_SIZE_LIST=`echo $MODEL_SIZE_LIST| xargs`

if [ -f tasks_kogpt/_args_gpt3_${MODEL_SIZE}.sh ]
then
    source tasks_kogpt/_args_gpt3_${MODEL_SIZE}.sh
else
    echo "[Usage]"
    echo "$0 <model> <task>"
    echo " <model>: one of '$MODEL_SIZE_LIST'"
    echo " <task> : one of '$TASK_LIST'"
    echo "          run all tasks if <task> is empty"
    echo
    echo "[Examples]"
    IFS=" ";for MODEL_SIZE in $MODEL_SIZE_LIST
    do
        echo "$0 $MODEL_SIZE"
        IFS=" ";echo "$0 $MODEL_SIZE kobest_boolq"
    done
    return 1
fi

return 0
