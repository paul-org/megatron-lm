#!/bin/bash
PWD=`pwd`
MODEL_SIZE=$1

if [ "125M" == "$MODEL_SIZE" ] || [ "1B" == "$MODEL_SIZE" ] || [ "8B" == "$MODEL_SIZE" ]
then
    echo "\$MODEL_SIZE: $MODEL_SIZE"
else
    echo "No argument of model size. e.g. '125M', '1B', '8B' "
    exit
fi

$PWD/tasks_kogpt/cola/scripts_sample/finetune.e10.sh $MODEL_SIZE
$PWD/tasks_kogpt/kobest_boolq/scripts_sample/finetune.e10.sh $MODEL_SIZE
$PWD/tasks_kogpt/kobest_nsmc/scripts_sample/finetune.e10.sh $MODEL_SIZE
$PWD/tasks_kogpt/kornli/scripts_sample/finetune.e10.sh $MODEL_SIZE
$PWD/tasks_kogpt/korsts/scripts_sample/finetune.e10.sh $MODEL_SIZE
$PWD/tasks_kogpt/nsmc/scripts_sample/finetune.e10.sh $MODEL_SIZE
$PWD/tasks_kogpt/paws/scripts_sample/finetune.e10.sh $MODEL_SIZE
$PWD/tasks_kogpt/ppl/scripts_sample/finetune.e10.sh $MODEL_SIZE
$PWD/tasks_kogpt/qpairs/scripts_sample/finetune.e10.sh $MODEL_SIZE
$PWD/tasks_kogpt/sk_marketing_mms/scripts_sample/finetune.e10.sh $MODEL_SIZE
