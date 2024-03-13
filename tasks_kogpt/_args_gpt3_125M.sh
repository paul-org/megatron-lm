# caller MUST define DATA_VERSION

# Finetuning
GPUS_PER_NODE=1
NNODES=1
WORLD_SIZE=$(($GPUS_PER_NODE * $NNODES))
PRETRAINED_CHECKPOINT="$PWD/checkpoints/gptL_125M_${DATA_VERSION}"
TP=1
PP=1
TOKENIZER_PATH=$(cat $PRETRAINED_CHECKPOINT/settings.json | jq '.vocab_file' | tr -d '"')

# Fewshot / PPL Evaluation
EVAL_GPUS_PER_NODE=1
EVAL_NNODES=1
EVAL_WORLD_SIZE=$(($EVAL_GPUS_PER_NODE * $EVAL_NNODES))
EVAL_PRETRAINED_CHECKPOINT=$PRETRAINED_CHECKPOINT
EVAL_TP=1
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

# batch_size must be a multiplier of 4. because we want to use `forward_fused_softmax()` function.
MICRO_BATCH_SIZE="32"
VALID_MICRO_BATCH_SIZE=$MICRO_BATCH_SIZE
if [ "$TASK" == "klue_mrc" ] || [ "$TASK" == "korquad" ] || [ "$TASK" == "mmlu" ] || [ "$TASK" == "sft" ]; then
    MICRO_BATCH_SIZE="16"
    VALID_MICRO_BATCH_SIZE="16"
    ACTIVATION_CHECKPOINTING_ARGS=""
elif [ "$TASK" == "kobest_hellaswag" ]; then
    MICRO_BATCH_SIZE="16"
    VALID_MICRO_BATCH_SIZE="16"
    ACTIVATION_CHECKPOINTING_ARGS="--recompute-granularity full --recompute-method uniform --recompute-num-layers 1"
else
    ACTIVATION_CHECKPOINTING_ARGS="--recompute-granularity full --recompute-method uniform --recompute-num-layers 1"
fi

SEQ_LEN=4096
ROPE_BASE=10000

MODEL_ARGS="\
    --pretrained-checkpoint $PRETRAINED_CHECKPOINT \
    --tensor-model-parallel-size $TP \
    --pipeline-model-parallel-size $PP \
    $ACTIVATION_CHECKPOINTING_ARGS \
    --tokenizer-type HFTokenizer \
    --vocab-file $TOKENIZER_PATH \
    --num-layers 12 \
    --hidden-size 768 \
    --num-attention-heads 12 \
    --seq-length $SEQ_LEN \
    --max-position-embeddings $SEQ_LEN \
    --rotary-base $ROPE_BASE \
    --position-embedding-type rope \
    --use-flash-attn \
    --disable-bias-linear \
    --normalization RMSNorm \
    --swiglu \
    --untie-embeddings-and-output-weights \
    --no-gradient-accumulation-fusion \
    --bf16"

EVAL_MODEL_ARGS="\
    --pretrained-checkpoint $EVAL_PRETRAINED_CHECKPOINT \
    --tensor-model-parallel-size $EVAL_TP \
    --pipeline-model-parallel-size $EVAL_PP \
    $ACTIVATION_CHECKPOINTING_ARGS \
    --tokenizer-type HFTokenizer \
    --vocab-file $TOKENIZER_PATH \
    --num-layers 12 \
    --hidden-size 768 \
    --num-attention-heads 12 \
    --seq-length $SEQ_LEN \
    --max-position-embeddings $SEQ_LEN \
    --overlapping-eval $SEQ_LEN \
    --rotary-base $ROPE_BASE \
    --position-embedding-type rope \
    --use-flash-attn \
    --disable-bias-linear \
    --normalization RMSNorm \
    --swiglu \
    --untie-embeddings-and-output-weights \
    --no-gradient-accumulation-fusion \
    --bf16"

LEARNING_RATE_ARGS="--lr 1.0e-4 \
    --min-lr 1e-7 \
    --lr-decay-style cosine \
    --lr-warmup-fraction 0.0013 \
    --weight-decay 1.0e-1"

FINETUNE_LEARNING_RATE_ARGS="--lr 1.0e-5 \
    --min-lr 1e-6 \
    --lr-decay-style cosine \
    --lr-warmup-fraction 0.1 \
    --weight-decay 1.0e-1"

REGULARIZATION_ARGS="--clip-grad 1.0 \
    --hidden-dropout 0.1 \
    --attention-dropout 0.1"

LOGGING_ARGS="--log-interval 100 \
    --eval-interval 0 \
    --eval-iters 1000"
