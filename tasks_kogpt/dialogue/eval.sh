#!/bin/bash

MODEL_SIZE=$1
SLURM_JOB_ID=$2

TASK="dialogue"
CHECKPOINT_PATH=checkpoints/${TASK}

source "tasks_kogpt/_args_gpt3_${MODEL_SIZE}.sh"

VALID_DATA="../subtask-dataset/dialogue/fewshot/test.k0.jsonl"

PRETRAINED_CHECKPOINT="$PWD/checkpoints/dialogue_${MODEL_SIZE}.${SLURM_JOB_ID}"
EVAL_PRETRAINED_CHECKPOINT="$PRETRAINED_CHECKPOINT/pp_merged"

python -m torch.distributed.launch $EVAL_DISTRIBUTED_ARGS tasks_kogpt/main.py \
    --task $TASK \
    --fewshot \
    --fewshot-k 1 \
    --valid-data $VALID_DATA \
    --micro-batch-size $MICRO_BATCH_SIZE \
    $EVAL_MODEL_ARGS \
    --pretrained-checkpoint $EVAL_PRETRAINED_CHECKPOINT \
    --top_p 0.9 \
    --top_k 8 \
    --temperature 1.0
