# caller MUST define DATA_VERSION

# Finetuning
GPUS_PER_NODE=8
NNODES=2
WORLD_SIZE=$(($GPUS_PER_NODE * $NNODES))
PRETRAINED_CHECKPOINT="$PWD/checkpoints/gpt3_18B_${DATA_VERSION}"
TP=4
PP=4

# Fewshot / PPL Evaluation
EVAL_GPUS_PER_NODE=4
EVAL_NNODES=1
EVAL_WORLD_SIZE=$(($EVAL_GPUS_PER_NODE * $EVAL_NNODES))
EVAL_PRETRAINED_CHECKPOINT="$PRETRAINED_CHECKPOINT/pp_merged"
EVAL_TP=4
EVAL_PP=1

DISTRIBUTED_ARGS="--nproc_per_node $GPUS_PER_NODE \
                  --nnodes $NNODES \
                  --node_rank 0 \
                  --master_addr localhost \
                  --master_port 6000"

EVAL_DISTRIBUTED_ARGS="--nproc_per_node $EVAL_GPUS_PER_NODE \
                  --nnodes $EVAL_NNODES \
                  --node_rank 0 \
                  --master_addr localhost \
                  --master_port 6000"

MICRO_BATCH_SIZE="8"

MODEL_ARGS="\
    --save-interval 100000 \
    --pretrained-checkpoint $PRETRAINED_CHECKPOINT \
    --tensor-model-parallel-size $TP \
    --pipeline-model-parallel-size $PP \
    --sequence-parallel \
    --DDP-impl torch \
    --tokenizer-type KoGPTTokenizer \
    --vocab-file $PWD/tokenizer/kogpt2.5.0_tokenizer-51200.json \
    --num-layers 40 \
    --hidden-size 6144 \
    --num-attention-heads 48 \
    --seq-length 1024 \
    --max-position-embeddings 1024 \
    --recompute-activations \
    --fp16"

EVAL_MODEL_ARGS="\
    --pretrained-checkpoint $EVAL_PRETRAINED_CHECKPOINT \
    --tensor-model-parallel-size $EVAL_TP \
    --pipeline-model-parallel-size $EVAL_PP \
    --sequence-parallel \
    --DDP-impl torch \
    --tokenizer-type KoGPTTokenizer \
    --vocab-file $PWD/tokenizer/kogpt2.5.0_tokenizer-51200.json \
    --num-layers 40 \
    --hidden-size 6144 \
    --num-attention-heads 48 \
    --seq-length 1024 \
    --max-position-embeddings 1024 \
    --recompute-activations \
    --no-load-optim \
    --no-load-rng \
    --fp16"

LEARNING_RATE_ARGS="--lr 1e-4 \
    --min-lr 1e-5 \
    --lr-decay-style cosine \
    --lr-warmup-fraction 0.0013 \
    --weight-decay 1.0e-1"

FINETUNE_LEARNING_RATE_ARGS="--lr 1.0e-6 \
    --lr-decay-style cosine \
    --lr-warmup-fraction 0.1 \
    --weight-decay 1.0e-1"

REGULARIZATION_ARGS="--clip-grad 1.0 \
    --hidden-dropout 0.1 \
    --attention-dropout 0.1"

LOGGING_ARGS="--log-interval 10 \
    --eval-interval 1000 \
    --eval-iters 1000"
