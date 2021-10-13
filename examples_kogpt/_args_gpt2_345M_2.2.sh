GPUS_PER_NODE=1
NNODES=1
WORLD_SIZE=$(($GPUS_PER_NODE*$NNODES))

DISTRIBUTED_ARGS="--nproc_per_node $GPUS_PER_NODE \
                  --nnodes $NNODES \
                  --node_rank 0 \
                  --master_addr localhost \
                  --master_port 6000"

PRETRAINED_CHECKPOINT=checkpoints/gpt2_345M_2.2

VALID_METRIC_FILE="tasks_kogpt/result/gpt2_345M_2.2_metrics.tsv"

MODEL_ARGS="--seed 1234 \
    --save-interval 100000 \
    --pretrained-checkpoint $PRETRAINED_CHECKPOINT \
    --tensor-model-parallel-size 1 \
    --pipeline-model-parallel-size 1 \
    --tokenizer-type KoGPTTokenizer \
    --tokenizer-file tokenizer/kogpt2.2.2_tokenizer-51200-balanced_x10.json \
    --num-layers 24 \
    --hidden-size 1024 \
    --num-attention-heads 16 \
    --seq-length 1024 \
    --max-position-embeddings 1024 \
    --micro-batch-size 4 \
    --global-batch-size 4 \
    --activations-checkpoint-method uniform \
    --fp16"

LEARNING_RATE_ARGS="--lr 1.0e-7 \
    --lr-decay-style linear \
    --lr-warmup-fraction 0.065 \
    --weight-decay 1.0e-1"

REGULARIZATION_ARGS="--clip-grad 1.0 \
    --hidden-dropout 0.1 \
    --attention-dropout 0.1"

LOGGING_ARGS="--log-interval 100 \
    --eval-interval 100 \
    --eval-iters 50 \
    --debug-print"
