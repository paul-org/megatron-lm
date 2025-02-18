#!/bin/bash
#SBATCH --job-name=1.3B
#SBATCH --nodes=60
#SBATCH --cpus-per-task=16
#SBATCH --gpus-per-node=8
#SBATCH --ntasks-per-node=8
#SBATCH --output=logs/%j.%x.info.log
#SBATCH --error=logs/%j.%x.error.log
#SBATCH --exclude=MDP-TITAN-GPU155

source $PWD/slurm/common.sh
source $PWD/slurm/platform/titan.sh
source $PWD/slurm/dataset/2024.02.07.sh

export NCCL_DEBUG=WARN

options=" \
    --tensor-model-parallel-size 1 \
    --pipeline-model-parallel-size 1 \
    --context-parallel-size 1 \
    --num-layers 24 \
    --hidden-size 2048 \
    --num-attention-heads 16 \
    --seq-length $SEQ_LEN \
    --max-position-embeddings $SEQ_LEN \
    --max-tokens-to-oom $SEQ_LEN \
    --position-embedding-type rope \
    --rotary-base $ROPE_BASE \
    --micro-batch-size 1 \
    --global-batch-size 240 \
    --train-samples $TRAIN_SAMPLES \
    --lr-wsd-decay-samples $LR_WSD_DECAY_SAMPLES \
    --lr-warmup-fraction 0.01 \
    --lr 6.0e-4 \
    --min-lr 0 \
    --lr-decay-style WSD \
    --log-interval 100 \
    --eval-iters 100 \
    --eval-interval 1000 \
    --reset-position-ids \
    --no-create-attention-mask-in-dataloader \
    --data-path $TRAIN_DATASET_PATH \
    --renormalize-blend-weights \
    --tokenizer-type HuggingFaceTokenizer \
    --tokenizer-model $TOK_PATH \
    --data-cache-path $IDX_PATH \
    --load $CHECKPOINT_PATH \
    --save $CHECKPOINT_PATH \
    --save-interval 10000 \
    --skt-config-path $CHECKPOINT_PATH/settings.json \
    --split 990,8,2 \
    --clip-grad 1.0 \
    --weight-decay 0.1 \
    --adam-beta2 0.95 \
    --init-method-std 0.014 \
    --tensorboard-dir $TENSORBOARD_PATH \
    --log-validation-ppl-to-tensorboard \
    --attention-softmax-in-fp32 \
    --bf16 \
    --sequence-parallel \
    --recompute-activations \
    --use-distributed-optimizer \
    --use-flash-attn \
    --disable-bias-linear \
    --normalization RMSNorm \
    --swiglu \
    --untie-embeddings-and-output-weights \
    --overlap-grad-reduce \
    --overlap-param-gather \
    "

run_cmd="$RUN_PREFIX PWD=$PWD python -u ${PWD}/pretrain_gpt.py ${options} $@"

echo MASTER_ADDR:$MASTER_ADDR
echo MASTER_PORT:$MASTER_PORT
echo WORLD_SIZE:$WORLD_SIZE
echo SLURM_NTASKS:$SLURM_NTASKS
echo $run_cmd

srun -l \
    --mpi=pmix --exclusive \
    --no-container-mount-home \
    --container-image="$ENROOT_IMAGE_PATH/megatron+24.10.sqsh" \
    --container-mounts="${MOUNT}" \
    --output=$LOG_PATH/%j.%x.log \
    bash -c "$run_cmd"
set +x

TITLE="finished"
MSG="$SLURM_JOB_ID $SLURM_JOB_NAME has been finished"
PAYLOAD="{\"text\": \"$TITLE \n\n $MSG\"}"
HOOK=https://hooks.slack.com/triggers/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
/usr/bin/curl -x "http://10.40.21.71:3128" -X POST -H 'Content-type: application/json' --data "$PAYLOAD" "$HOOK" > /dev/null
