#!/bin/bash

TASK="dialogue"
CHECKPOINT_PATH=checkpoints/${TASK}
DATA_VERSION=0.1.6

source "tasks_kogpt/_args_gpt3_18B.sh"

TRAIN_DATA="../subtask-dataset/dialogue/train.jsonl"
VALID_DATA="../subtask-dataset/dialogue/test.jsonl"

PRETRAINED_CHECKPOINT="$PWD/checkpoints/dialogue_18B.2004"
EVAL_PRETRAINED_CHECKPOINT="$PRETRAINED_CHECKPOINT/pp_merged"
EVAL_MODEL_ARGS="\
    --pretrained-checkpoint $EVAL_PRETRAINED_CHECKPOINT \
    --tensor-model-parallel-size $EVAL_TP \
    --pipeline-model-parallel-size $EVAL_PP \
    --tokenizer-type KoGPTTokenizer \
    --tokenizer-file $PWD/tokenizer/kogpt2.5.0_tokenizer-51200.json \
    --num-layers 40 \
    --hidden-size 6144 \
    --num-attention-heads 48 \
    --seq-length 1024 \
    --max-position-embeddings 1024 \
    --activations-checkpoint-method uniform \
    --no-load-optim \
    --no-load-rng \
    --fp16"

python -m torch.distributed.launch $EVAL_DISTRIBUTED_ARGS tasks_kogpt/main.py \
    --task $TASK \
    --fewshot \
    --fewshot-k 1 \
    --valid-data $VALID_DATA \
    --micro-batch-size $MICRO_BATCH_SIZE \
    $EVAL_MODEL_ARGS
