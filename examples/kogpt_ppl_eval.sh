#! /bin/bash

GPUS_PER_NODE=4
NNODES=1
WORLD_SIZE=$(($GPUS_PER_NODE*$NNODES))

MP_SIZE=2
PIPE_SIZE=2

DISTRIBUTED_ARGS="--nproc_per_node $GPUS_PER_NODE \
                  --nnodes $NNODES \
                  --node_rank 0 \
                  --master_addr localhost \
                  --master_port 6000"

VALID_DATA=$1
echo $VALID_DATA

TASK="KOGPT_PPL"

PRETRAINED_CHECKPOINT=checkpoints/gpt2_1B_test_metalearn/

PYTHONPATH=. python -m torch.distributed.launch $DISTRIBUTED_ARGS tasks/main.py \
               --task $TASK \
               --seed 1234 \
               --valid-data $VALID_DATA \
               --tokenizer-type KoGPTTokenizer \
               --tokenizer-file $TOK_MODEL \
               --load $PRETRAINED_CHECKPOINT \
               --tensor-model-parallel-size $MP_SIZE \
               --pipeline-model-parallel-size $PIPE_SIZE \
               --num-layers 24 \
               --hidden-size 1920 \
               --num-attention-heads 16 \
               --seq-length 1024 \
               --max-position-embeddings 1024 \
               --micro-batch-size 64 \
               --log-interval 10 \
               --eval-interval 100 \
               --eval-iters 50 \
               --fp16 \
               --scaled-upper-triang-masked-softmax-fusion true \
               --no-load-optim \
               --no-load-rng
