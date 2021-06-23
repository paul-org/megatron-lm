#!/bin/bash
source "tasks_kogpt/_args_gpt3_125M.sh"
source "tasks_kogpt/_args_pretrain_data_0.1.6.sh"

TASK="ppl"

for VALID_DATA in $PPL_DATASET_PATH
do
    echo $VALID_DATA
    python -m torch.distributed.launch $DISTRIBUTED_ARGS tasks_kogpt/main.py \
        --task $TASK \
        --valid-data $VALID_DATA \
        --data-impl mmap \
        --micro-batch-size 64 \
        $MODEL_ARGS $FINETUNE_LEARNING_RATE_ARGS $REGULARIZATION_ARGS $LOGGING_ARGS
done
