MODEL_SIZE=$1
DATA_VERSION=$2
TASK=semi_auto_eval
DATASET_DIR_PATH=${PWD}/../subtask-dataset/semi_auto_eval
TOP_K=5

python ${DATASET_DIR_PATH}/convert.py \
    ${DATASET_DIR_PATH}/raw/human_annotation.txt \
    ${DATASET_DIR_PATH}/fewshot/test.k0.jsonl \
    ${DATASET_DIR_PATH}/fewshot/meta.jsonl \
    ${DATASET_DIR_PATH}/raw/followup_utterance.json

python ${DATASET_DIR_PATH}/split_corpus.py \
    --meta_fn ${DATASET_DIR_PATH}/fewshot/meta.jsonl \
    --corpus_fn ${DATASET_DIR_PATH}/raw/human_annotation.txt \
    --dev_corpus_fn ${DATASET_DIR_PATH}/raw/human_annotation.dev.txt \
    --test_corpus_fn ${DATASET_DIR_PATH}/raw/human_annotation.test.txt \
    --dev_ratio 0.5

python ${DATASET_DIR_PATH}/generate_fu.py \
    ${DATASET_DIR_PATH}/raw/fu_candidates.json \
    ${DATASET_DIR_PATH}/raw/fu_candidates.converted.json

rm -f ${PWD}/tasks_kogpt/result/full/semi_auto_eval/selected_fus.json

source ${PWD}/tasks_kogpt/_args_gpt3_${MODEL_SIZE}.sh

JOB_GROUP=$(date +"%Y-%m-%d")

mkdir -p ${PWD}/tasks_kogpt/result/full/semi_auto_eval

# Fit
CATEGORY=coherent
sbatch -N ${EVAL_NNODES} --job-name=FED_${CATEGORY} \
    --gpus-per-node=${EVAL_GPUS_PER_NODE} \
    --ntasks-per-node=${EVAL_GPUS_PER_NODE} \
    ${PWD}/tasks_kogpt/semi_auto_eval/slurm_train.sub.sh \
    ${MODEL_SIZE} ${DATA_VERSION} ${CATEGORY} ${JOB_GROUP}

CATEGORY=errors_recovery
sbatch -N ${EVAL_NNODES} --job-name=FED_${CATEGORY} \
    --gpus-per-node=${EVAL_GPUS_PER_NODE} \
    --ntasks-per-node=${EVAL_GPUS_PER_NODE} \
    ${PWD}/tasks_kogpt/semi_auto_eval/slurm_train.sub.sh \
    ${MODEL_SIZE} ${DATA_VERSION} ${CATEGORY} ${JOB_GROUP}

CATEGORY=consistent
sbatch -N ${EVAL_NNODES} --job-name=FED_${CATEGORY} \
    --gpus-per-node=${EVAL_GPUS_PER_NODE} \
    --ntasks-per-node=${EVAL_GPUS_PER_NODE} \
    ${PWD}/tasks_kogpt/semi_auto_eval/slurm_train.sub.sh \
    ${MODEL_SIZE} ${DATA_VERSION} ${CATEGORY} ${JOB_GROUP}

CATEGORY=diversity
sbatch -N ${EVAL_NNODES} --job-name=FED_${CATEGORY} \
    --gpus-per-node=${EVAL_GPUS_PER_NODE} \
    --ntasks-per-node=${EVAL_GPUS_PER_NODE} \
    ${PWD}/tasks_kogpt/semi_auto_eval/slurm_train.sub.sh \
    ${MODEL_SIZE} ${DATA_VERSION} ${CATEGORY} ${JOB_GROUP}

CATEGORY=depth
sbatch -N ${EVAL_NNODES} --job-name=FED_${CATEGORY} \
    --gpus-per-node=${EVAL_GPUS_PER_NODE} \
    --ntasks-per-node=${EVAL_GPUS_PER_NODE} \
    ${PWD}/tasks_kogpt/semi_auto_eval/slurm_train.sub.sh \
    ${MODEL_SIZE} ${DATA_VERSION} ${CATEGORY} ${JOB_GROUP}

CATEGORY=likeable
sbatch -N ${EVAL_NNODES} --job-name=FED_${CATEGORY} \
    --gpus-per-node=${EVAL_GPUS_PER_NODE} \
    --ntasks-per-node=${EVAL_GPUS_PER_NODE} \
    ${PWD}/tasks_kogpt/semi_auto_eval/slurm_train.sub.sh \
    ${MODEL_SIZE} ${DATA_VERSION} ${CATEGORY} ${JOB_GROUP}

CATEGORY=understand
sbatch -N ${EVAL_NNODES} --job-name=FED_${CATEGORY} \
    --gpus-per-node=${EVAL_GPUS_PER_NODE} \
    --ntasks-per-node=${EVAL_GPUS_PER_NODE} \
    ${PWD}/tasks_kogpt/semi_auto_eval/slurm_train.sub.sh \
    ${MODEL_SIZE} ${DATA_VERSION} ${CATEGORY} ${JOB_GROUP}

# CATEGORY=flexible
# sbatch -N ${EVAL_NNODES} --job-name=FED_${CATEGORY} \
#     --gpus-per-node=${EVAL_GPUS_PER_NODE} \
#     --ntasks-per-node=${EVAL_GPUS_PER_NODE} \
#     ${PWD}/tasks_kogpt/semi_auto_eval/slurm_train.sub.sh \
#     ${MODEL_SIZE} ${DATA_VERSION} ${CATEGORY} ${JOB_GROUP}

CATEGORY=informative
sbatch -N ${EVAL_NNODES} --job-name=FED_${CATEGORY} \
    --gpus-per-node=${EVAL_GPUS_PER_NODE} \
    --ntasks-per-node=${EVAL_GPUS_PER_NODE} \
    ${PWD}/tasks_kogpt/semi_auto_eval/slurm_train.sub.sh \
    ${MODEL_SIZE} ${DATA_VERSION} ${CATEGORY} ${JOB_GROUP}

CATEGORY=inquisitive
sbatch -N ${EVAL_NNODES} --job-name=FED_${CATEGORY} \
    --gpus-per-node=${EVAL_GPUS_PER_NODE} \
    --ntasks-per-node=${EVAL_GPUS_PER_NODE} \
    ${PWD}/tasks_kogpt/semi_auto_eval/slurm_train.sub.sh \
    ${MODEL_SIZE} ${DATA_VERSION} ${CATEGORY} ${JOB_GROUP}

CATEGORY=overall
sbatch -N ${EVAL_NNODES} --job-name=FED_${CATEGORY} \
    --gpus-per-node=${EVAL_GPUS_PER_NODE} \
    --ntasks-per-node=${EVAL_GPUS_PER_NODE} \
    ${PWD}/tasks_kogpt/semi_auto_eval/slurm_train.sub.sh \
    ${MODEL_SIZE} ${DATA_VERSION} ${CATEGORY} ${JOB_GROUP}

sleep 30s

JOB_ID_LIST=$(squeue | grep FED | awk '{print $1}' | xargs | sed 's/ /,/g')
echo ${JOB_ID_LIST}

source ${PWD}/tasks_kogpt/_args_gpt3_${MODEL_SIZE}.sh

sbatch -N ${EVAL_NNODES} \
    --dependency=after:${JOB_ID_LIST} --job-name=FED_TEST \
    --gpus-per-node=${EVAL_GPUS_PER_NODE} \
    --ntasks-per-node=${EVAL_GPUS_PER_NODE} \
    ${PWD}/tasks_kogpt/semi_auto_eval/slurm_test.sh \
    ${MODEL_SIZE} ${DATA_VERSION} ${JOB_GROUP}

echo "Done :-)"
