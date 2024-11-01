#!/bin/bash
#SBATCH --job-name=800M-pretrain-mamba-bybrid
#SBATCH --nodes=2
#SBATCH --cpus-per-task=16
#SBATCH --gpus-per-node=8
#SBATCH --ntasks-per-node=8
#SBATCH --output=logs/%j.%x.info.log
#SBATCH --error=logs/%j.%x.error.log

source $PWD/slurm/common.sh
source $PWD/slurm/platform/titan.sh
source $PWD/slurm/dataset/2024.08.08.over.4k_mix_v2_200B.sh

export NCCL_DEBUG=WARN
SEQ_LEN=16384
TORCH_LOGS="+dynamo"
TORCHDYNAMO_VERBOSE=1

options=" \
       --tensor-model-parallel-size 1 \
       --sequence-parallel \
       --context-parallel-size 1 \
       --pipeline-model-parallel-size 1 \
       --use-distributed-optimizer \
       --overlap-param-gather \
       --overlap-grad-reduce \
       --untie-embeddings-and-output-weights \
       --init-method-std 0.02 \
       --position-embedding-type none \
       --num-layers 48 \
       --hidden-size 1024 \
       --num-attention-heads 16 \
       --group-query-attention \
       --num-query-groups 8 \
       --hybrid-attention-ratio 0.08 \
       --hybrid-mlp-ratio 0.5 \
       --seq-length ${SEQ_LEN} \
       --max-position-embeddings ${SEQ_LEN} \
       --train-samples ${TRAIN_SAMPLES} \
       --lr-warmup-fraction 0.01 \
       --lr-decay-samples ${LR_DECAY_SAMPLES} \
       --save ${CHECKPOINT_PATH} \
       --load ${CHECKPOINT_PATH} \
       --data-path ${TRAIN_DATASET_PATH} \
       --data-cache-path ${IDX_PATH} \
       --split 99,1,0 \
       --tokenizer-type HuggingFaceTokenizer \
       --tokenizer-model ${TOK_PATH} \
       --micro-batch-size 1 \
       --global-batch-size 32 \
       --lr 2.5e-4 \
       --min-lr 2.5e-5 \
       --lr-decay-style cosine \
       --weight-decay 0.1 \
       --clip-grad 1.0 \
       --attention-dropout 0.0 \
       --hidden-dropout 0.0 \
       --disable-bias-linear \
       --normalization RMSNorm \
       --adam-beta1 0.9 \
       --adam-beta2 0.95 \
       --log-interval 10 \
       --save-interval 5000 \
       --eval-interval 5000 \
       --eval-iters 32 \
       --bf16 \
       --spec megatron.core.models.mamba.mamba_layer_specs mamba_stack_spec \
       --no-create-attention-mask-in-dataloader \
       --log-validation-ppl-to-tensorboard \
       --tensorboard-dir ${TENSORBOARD_PATH} \
       --skt-config-path $CHECKPOINT_PATH/settings.json \
       --ckpt-format torch \
       "

run_cmd="$RUN_PREFIX PWD=$PWD python -u ${PWD}/pretrain_mamba.py ${options} $@"

echo MASTER_ADDR:$MASTER_ADDR
echo MASTER_PORT:$MASTER_PORT
echo WORLD_SIZE:$WORLD_SIZE
echo SLURM_NTASKS:$SLURM_NTASKS
echo $run_cmd

#--container-image="$ENROOT_IMAGE_PATH/megatron+24.03.sqsh" \

srun -l \
    --mpi=pmix --exclusive \
    --no-container-mount-home \
    --container-image="/t1data/users/kmswin7/Megatron-LM/enroot/megatron+24.97.sqsh" \
    --container-mounts="${MOUNT}" \
    --output=$LOG_PATH/%j.%x.log \
    bash -c "$run_cmd"
set +x