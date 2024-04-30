MODEL_SIZE=$1
DATA_VERSION=$2
CATEGORY=$3
TASK=semi_auto_eval
DATASET_DIR_PATH=${PWD}/../subtask-dataset/semi_auto_eval

python ${DATASET_DIR_PATH}/convert.py \
    ${DATASET_DIR_PATH}/raw/human_annotation.dev.txt \
    ${DATASET_DIR_PATH}/fewshot/test.k0.${CATEGORY}.jsonl \
    ${DATASET_DIR_PATH}/fewshot/meta.dev.${CATEGORY}.jsonl \
    ${DATASET_DIR_PATH}/raw/fu_candidates.converted.json \
    ${CATEGORY}

rm -rf ${HOME}/.cache/huggingface

source tasks_kogpt/_args_gpt3_${MODEL_SIZE}.sh

FEWSHOT_K=1
EVAL_PRETRAINED_CHECKPOINT=${PWD}/checkpoints/dialogue_${MODEL_SIZE}.${DATA_VERSION}
VALID_DATA=${DATASET_DIR_PATH}/fewshot/test.k0.${CATEGORY}.jsonl
VALID_PREDICT_FILE=${PWD}/tasks_kogpt/result/full/semi_auto_eval/predict.jsonl
VALID_METRIC_FILE=${PWD}/tasks_kogpt/result/full/semi_auto_eval/metric.tsv
MICRO_BATCH_SIZE=8

python -m torch.distributed.launch $EVAL_DISTRIBUTED_ARGS tasks_kogpt/main.py \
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

mv ${PWD}/tasks_kogpt/result/full/semi_auto_eval/full.predict.jsonl \
    ${PWD}/tasks_kogpt/result/full/semi_auto_eval/full.predict.${CATEGORY}.jsonl

python ${PWD}/tasks_kogpt/semi_auto_eval/get_rank.py \
    --hyp_fn ${PWD}/tasks_kogpt/result/full/semi_auto_eval/full.predict.${CATEGORY}.jsonl \
    --ref_fn ${DATASET_DIR_PATH}/fewshot/meta.dev.${CATEGORY}.jsonl \
    --fu_fn ${DATASET_DIR_PATH}/raw/fu_candidates.converted.json \
    --category ${CATEGORY} \
    --top_k 1000 \
    --output_fn ${PWD}/tasks_kogpt/result/full/semi_auto_eval/selected_fus.${CATEGORY}.json

python ${PWD}/tasks_kogpt/semi_auto_eval/collect_results.py \
    --input_fn ${PWD}/tasks_kogpt/result/full/semi_auto_eval/selected_fus.${CATEGORY}.json \
    --output_fn ${PWD}/tasks_kogpt/result/full/semi_auto_eval/selected_fus.json \
    --category ${CATEGORY}
