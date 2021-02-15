#!/bin/bash
WORLD_SIZE=1

DISTRIBUTED_ARGS="--nproc_per_node $WORLD_SIZE \
                  --nnodes 1 \
                  --node_rank 0 \
                  --master_addr localhost \
                  --master_port 6000"

TRAIN_DATA="../data/nsmc/ratings_train.txt"
VALID_DATA="../data/nsmc/ratings_test.txt"
VOCAB_FILE="../data/tokenizer/kogpt2.2.2_tokenizer-51200-balanced_x10.json"
PRETRAINED_CHECKPOINT=../checkpoints/iter_0120000
CHECKPOINT_PATH=../checkpoints/nsmc

python -m torch.distributed.launch $DISTRIBUTED_ARGS ./tasks/main.py \
               --task nsmc \
               --num-classes 2 \
               --seed 1234 \
               --train-data $TRAIN_DATA \
               --valid-data $VALID_DATA \
               --tokenizer-type KoGPTTokenizer \
               --tokenizer-file $VOCAB_FILE \
               --epochs 3 \
               --pretrained-checkpoint $PRETRAINED_CHECKPOINT \
               --tensor-model-parallel-size 1 \
               --num-layers 24 \
               --hidden-size 1024 \
               --num-attention-heads 16 \
               --micro-batch-size 4 \
               --checkpoint-activations \
               --lr 1.0e-5 \
               --lr-decay-style linear \
               --lr-warmup-fraction 0.06 \
               --seq-length 512 \
               --max-position-embeddings 512 \
               --save-interval 100000 \
               --save $CHECKPOINT_PATH \
               --log-interval 10 \
               --eval-interval 100 \
               --eval-iters 50 \
               --weight-decay 1.0e-1 \
               --clip-grad 1.0 \
               --hidden-dropout 0.1 \
               --attention-dropout 0.1 \
               --fp16 \
               --scaled-upper-triang-masked-softmax-fusion true
