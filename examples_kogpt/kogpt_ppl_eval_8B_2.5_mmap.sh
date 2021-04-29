#!/bin/bash

GPUS_PER_NODE=8
NNODES=1
WORLD_SIZE=$(($GPUS_PER_NODE*$NNODES))

TENSOR_MP_SIZE=8
PIPELINE_MP_SIZE=1

DISTRIBUTED_ARGS="--nproc_per_node $GPUS_PER_NODE \
                  --nnodes $NNODES \
                  --node_rank 0 \
                  --master_addr localhost \
                  --master_port 6000"

# download dataset from `s3://skt-lsl-apne2/data/` to `data/`
VALID_DATA=data/corpus_GPT2.5/BIN/test/daum_100.test_text_document
echo $VALID_DATA
# download pretrained checkpoints from `s3://skt-lsl-apne2/model/` to `checkpoints/`
PRETRAINED_CHECKPOINT=checkpoints/gpt3_8B_2.5
TOK_PATH=tokenizer/kogpt2.5.0_tokenizer-51200.json

python -m torch.distributed.launch $DISTRIBUTED_ARGS tasks/main.py \
               --task KOGPT_PPL \
               --finetune \
               --seed 1234 \
               --valid-data $VALID_DATA \
               --data-impl mmap \
               --tokenizer-type KoGPTTokenizer \
               --tokenizer-file $TOK_PATH \
               --load $PRETRAINED_CHECKPOINT \
               --tensor-model-parallel-size $TENSOR_MP_SIZE \
               --pipeline-model-parallel-size $PIPELINE_MP_SIZE \
               --num-layers 36 \
               --hidden-size 4096 \
               --num-attention-heads 32 \
               --micro-batch-size 64 \
               --seq-length 2048 \
               --max-position-embeddings 2048 \
               --log-interval 10 \
               --eval-interval 100 \
               --eval-iters 50 \
               --fp16 \
               --no-load-optim \
               --no-load-rng
