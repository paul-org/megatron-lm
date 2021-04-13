#! /bin/bash


# fix below paths 
PRETRAINED_CHECKPOINT="eval_checkpoints_80k"
TOK_MODEL="tokenizer/kogpt2.2.2_tokenizer-51200-balanced_x10.json"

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

TRAIN_DATA="../subtask-dataset/korsts/sts-train.tsv"
VALID_DATA="../subtask-dataset/korsts/sts-test.tsv"
TOK_PATH=tokenizer/kogpt2.5.0_tokenizer-51200.json
PRETRAINED_CHECKPOINT=checkpoints/gpt3_8B_2.5
CHECKPOINT_PATH=checkpoints/korsts

export NCCL_SOCKET_IFNAME=eth0
# export NCCL_TREE_THRESHOLD=0
export NCCL_IB_DISABLE=1
export NCCL_DEBUG=INFO


PYTHONPATH=. python -m torch.distributed.launch $DISTRIBUTED_ARGS tasks/main.py \
               --task korsts \
               --finetune \
               --seed 1234 \
               --train-data $TRAIN_DATA \
               --valid-data $VALID_DATA \
               --tokenizer-type KoGPTTokenizer \
               --tokenizer-file $TOK_PATH \
               --epochs 5 \
               --pretrained-checkpoint $PRETRAINED_CHECKPOINT \
               --tensor-model-parallel-size $MP_SIZE \
               --pipeline-model-parallel-size $PIPE_SIZE \
               --num-layers 24 \
               --hidden-size 1920 \
               --num-attention-heads 16 \
               --seq-length 512 \
               --max-position-embeddings 1024 \
               --micro-batch-size 128 \
               --checkpoint-activations \
               --lr 5.0e-5 \
               --lr-decay-style linear \
               --lr-warmup-fraction 0.065 \
               --save-interval 100000 \
               --save $CHECKPOINT_PATH \
               --tensorboard-dir $CHECKPOINT_PATH \
               --log-interval 10 \
               --eval-interval 100 \
               --eval-iters 50 \
               --weight-decay 1.0e-1 \
               --clip-grad 1.0 \
               --hidden-dropout 0.1 \
               --attention-dropout 0.1 \
               --fp16 \
               --scaled-upper-triang-masked-softmax-fusion true
