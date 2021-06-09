#!/bin/bash

source "examples_kogpt/_args_gpt2_345M_2.2.sh"
source "examples_kogpt/_args_pretrain_data_2.2.sh"

TASK="ppl"

for VALID_DATA in $PPL_DATASET_PATH
do
    echo $VALID_DATA
    python -m torch.distributed.launch $DISTRIBUTED_ARGS tasks_kogpt/main.py \
        --task $TASK \
        --evaluate \
        --fewshot-k -1 \
        --valid-data $VALID_DATA \
        --data-impl mmap \
        $MODEL_ARGS $LEARNING_RATE_ARGS $REGULARIZATION_ARGS $LOGGING_ARGS
done
