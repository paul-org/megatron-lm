#!/bin/bash
#SBATCH --job-name=fewshot
#SBATCH --output=tasks_kogpt/logs/%j.%x.info.log
#SBATCH --error=tasks_kogpt/logs/%j.%x.error.log

export MASTER_ADDR=$(hostname -i | cut -d' ' -f1)
export MASTER_PORT=$(comm -23 <(seq 49152 65535 | sort) <(ss -Htan | awk '{print $4}' | cut -d':' -f2 | sort -u) | shuf | head -n 1)
export WORLD_SIZE=$((SLURM_JOB_NUM_NODES * SLURM_GPUS_PER_NODE))
export NCCL_IB_GID_INDEX=3
export NCCL_IB_HCA=mlx5_0,mlx5_2,mlx5_6,mlx5_8,mlx5_10,mlx5_12,mlx5_14,mlx5_16
export NCCL_IB_SL=5

MODEL_SIZE=$1
DATA_VERSION=$2
TASK=semi_auto_eval
DATASET_DIR_PATH=${PWD}/../subtask-dataset/semi_auto_eval
TOP_K=5
JOB_GROUP=$3

CATEGORY=coherent
python ${PWD}/tasks_kogpt/semi_auto_eval/collect_results.py \
    --input_fn ${PWD}/tasks_kogpt/result/full/semi_auto_eval/selected_fus.${CATEGORY}.json \
    --output_fn ${PWD}/tasks_kogpt/result/full/semi_auto_eval/selected_fus.json \
    --category ${CATEGORY}

CATEGORY=errors_recovery
python ${PWD}/tasks_kogpt/semi_auto_eval/collect_results.py \
    --input_fn ${PWD}/tasks_kogpt/result/full/semi_auto_eval/selected_fus.${CATEGORY}.json \
    --output_fn ${PWD}/tasks_kogpt/result/full/semi_auto_eval/selected_fus.json \
    --category ${CATEGORY}

CATEGORY=consistent
python ${PWD}/tasks_kogpt/semi_auto_eval/collect_results.py \
    --input_fn ${PWD}/tasks_kogpt/result/full/semi_auto_eval/selected_fus.${CATEGORY}.json \
    --output_fn ${PWD}/tasks_kogpt/result/full/semi_auto_eval/selected_fus.json \
    --category ${CATEGORY}

CATEGORY=diversity
python ${PWD}/tasks_kogpt/semi_auto_eval/collect_results.py \
    --input_fn ${PWD}/tasks_kogpt/result/full/semi_auto_eval/selected_fus.${CATEGORY}.json \
    --output_fn ${PWD}/tasks_kogpt/result/full/semi_auto_eval/selected_fus.json \
    --category ${CATEGORY}

CATEGORY=depth
python ${PWD}/tasks_kogpt/semi_auto_eval/collect_results.py \
    --input_fn ${PWD}/tasks_kogpt/result/full/semi_auto_eval/selected_fus.${CATEGORY}.json \
    --output_fn ${PWD}/tasks_kogpt/result/full/semi_auto_eval/selected_fus.json \
    --category ${CATEGORY}

CATEGORY=likeable
python ${PWD}/tasks_kogpt/semi_auto_eval/collect_results.py \
    --input_fn ${PWD}/tasks_kogpt/result/full/semi_auto_eval/selected_fus.${CATEGORY}.json \
    --output_fn ${PWD}/tasks_kogpt/result/full/semi_auto_eval/selected_fus.json \
    --category ${CATEGORY}

CATEGORY=understand
python ${PWD}/tasks_kogpt/semi_auto_eval/collect_results.py \
    --input_fn ${PWD}/tasks_kogpt/result/full/semi_auto_eval/selected_fus.${CATEGORY}.json \
    --output_fn ${PWD}/tasks_kogpt/result/full/semi_auto_eval/selected_fus.json \
    --category ${CATEGORY}

# CATEGORY=flexible
# python ${PWD}/tasks_kogpt/semi_auto_eval/collect_results.py \
#     --input_fn ${PWD}/tasks_kogpt/result/full/semi_auto_eval/selected_fus.${CATEGORY}.json \
#     --output_fn ${PWD}/tasks_kogpt/result/full/semi_auto_eval/selected_fus.json \
#     --category ${CATEGORY}

CATEGORY=informative
python ${PWD}/tasks_kogpt/semi_auto_eval/collect_results.py \
    --input_fn ${PWD}/tasks_kogpt/result/full/semi_auto_eval/selected_fus.${CATEGORY}.json \
    --output_fn ${PWD}/tasks_kogpt/result/full/semi_auto_eval/selected_fus.json \
    --category ${CATEGORY}

CATEGORY=inquisitive
python ${PWD}/tasks_kogpt/semi_auto_eval/collect_results.py \
    --input_fn ${PWD}/tasks_kogpt/result/full/semi_auto_eval/selected_fus.${CATEGORY}.json \
    --output_fn ${PWD}/tasks_kogpt/result/full/semi_auto_eval/selected_fus.json \
    --category ${CATEGORY}

CATEGORY=overall
python ${PWD}/tasks_kogpt/semi_auto_eval/collect_results.py \
    --input_fn ${PWD}/tasks_kogpt/result/full/semi_auto_eval/selected_fus.${CATEGORY}.json \
    --output_fn ${PWD}/tasks_kogpt/result/full/semi_auto_eval/selected_fus.json \
    --category ${CATEGORY}

cp -f ${PWD}/tasks_kogpt/result/full/semi_auto_eval/selected_fus.json \
    ${PWD}/tasks_kogpt/result/full/semi_auto_eval/selected_fus.${MODEL_SIZE}.${DATA_VERSION}.${JOB_GROUP}.json

python ${DATASET_DIR_PATH}/pick_fu.py \
    ${PWD}/tasks_kogpt/result/full/semi_auto_eval/selected_fus.${MODEL_SIZE}.${DATA_VERSION}.${JOB_GROUP}.json \
    ${PWD}/tasks_kogpt/result/full/semi_auto_eval/selected_fus.top_k.json \
    ${TOP_K}

python ${DATASET_DIR_PATH}/convert.py \
    ${DATASET_DIR_PATH}/raw/human_annotation.test.txt \
    ${DATASET_DIR_PATH}/fewshot/test.k0.jsonl \
    ${DATASET_DIR_PATH}/fewshot/meta.test.jsonl \
    ${PWD}/tasks_kogpt/result/full/semi_auto_eval/selected_fus.top_k.json

rm -rf ${HOME}/.cache/huggingface

source tasks_kogpt/_args_gpt3_${MODEL_SIZE}.sh

WORLD_SIZE=$EVAL_WORLD_SIZE
LOG_PATH=$PWD/tasks_kogpt/logs
ENROOT_IMAGE_PATH=$PWD/enroot_image

FEWSHOT_K=1
EVAL_PRETRAINED_CHECKPOINT=${PWD}/checkpoints/dialogue_${MODEL_SIZE}.${DATA_VERSION}
VALID_DATA=${DATASET_DIR_PATH}/fewshot/test.k0.jsonl
VALID_PREDICT_FILE=${PWD}/tasks_kogpt/result/full/semi_auto_eval/predict.jsonl
VALID_METRIC_FILE=${PWD}/tasks_kogpt/result/full/semi_auto_eval/metric.tsv
MICRO_BATCH_SIZE=8

options=" \
    --task ${TASK} \
    --fewshot \
    --fewshot-k $FEWSHOT_K \
    --valid-data $VALID_DATA \
    --valid-predict-file $VALID_PREDICT_FILE \
    --valid-metric-file $VALID_METRIC_FILE \
    --micro-batch-size $MICRO_BATCH_SIZE \
    $MODEL_ARGS \
    $EVAL_ARGS \
    --pretrained-checkpoint $EVAL_PRETRAINED_CHECKPOINT
"

run_cmd="HOME=/tmp PWD=$PWD python -u $PWD/tasks_kogpt/main.py $options"

echo SLURMN_JOB_ID:${SLURM_JOB_ID}
echo WORLD_SIZE:$WORLD_SIZE
echo $run_cmd

srun -l \
    --container-image="$ENROOT_IMAGE_PATH/megatron+24.03.sqsh" \
    --container-mounts="/t1data:/t1data,/tmp/enroot-data/user-$UID:/tmp" \
    --output=$LOG_PATH/%j.$MODEL_SIZE.$TASK.fewshot.k$FEWSHOT_K.log \
    sh -c "$run_cmd"
set +x

python ${PWD}/tasks_kogpt/semi_auto_eval/get_score.py \
    --hyp_fn ${PWD}/tasks_kogpt/result/full/semi_auto_eval/${SLURM_JOB_ID}.predict.jsonl \
    --ref_fn ${DATASET_DIR_PATH}/fewshot/meta.test.jsonl

python ${PWD}/tasks_kogpt/semi_auto_eval/agg.py \
    ${PWD}/tasks_kogpt/result/full/semi_auto_eval/${SLURM_JOB_ID}.predict.jsonl \
    ${DATASET_DIR_PATH}/fewshot/test.k0.jsonl \
    ${DATASET_DIR_PATH}/fewshot/meta.test.jsonl \
    ${PWD}/tasks_kogpt/result/full/semi_auto_eval/agg.json
