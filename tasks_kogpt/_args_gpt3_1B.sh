PWD=`pwd`

GPUS_PER_NODE=8
NNODES=1
WORLD_SIZE=$(($GPUS_PER_NODE*$NNODES))

DISTRIBUTED_ARGS="--nproc_per_node $GPUS_PER_NODE \
                  --nnodes $NNODES \
                  --node_rank 0 \
                  --master_addr localhost \
                  --master_port 6000"

PRETRAINED_CHECKPOINT="$PWD/checkpoints/gpt3_1B_0.1.6"

VALID_METRIC_FILE="$PWD/tasks_kogpt/result/gpt3_1B_0.1.6.tsv"

MODEL_ARGS="--seed 1234 \
    --save-interval 100000 \
    --pretrained-checkpoint $PRETRAINED_CHECKPOINT \
    --tensor-model-parallel-size 4 \
    --pipeline-model-parallel-size 2 \
    --tokenizer-type KoGPTTokenizer \
    --tokenizer-file $PWD/tokenizer/kogpt2.5.0_tokenizer-51200.json \
    --num-layers 24 \
    --hidden-size 1920 \
    --num-attention-heads 16 \
    --seq-length 1024 \
    --max-position-embeddings 1024 \
    --checkpoint-activations \
    --fp16"

LEARNING_RATE_ARGS="--lr 1.2e-4 \
    --min-lr 1.0e-5 \
    --lr-decay-style cosine \
    --lr-warmup-fraction 0.0013 \
    --weight-decay 1.0e-1"

REGULARIZATION_ARGS="--clip-grad 1.0 \
    --hidden-dropout 0.1 \
    --attention-dropout 0.1"

LOGGING_ARGS="--log-interval 10 \
    --eval-interval 1000 \
    --eval-iters 1000"
