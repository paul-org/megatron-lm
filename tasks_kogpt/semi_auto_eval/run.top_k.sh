MODEL_SIZE=$1
DATA_VERSION=$2
TASK=semi_auto_eval
DATASET_DIR_PATH=${PWD}/../subtask-dataset/semi_auto_eval
TOP_K=$3

# Test
python ${DATASET_DIR_PATH}/pick_fu.py \
    ${PWD}/tasks_kogpt/result/full/semi_auto_eval/selected_fus.${MODEL_SIZE}.${DATA_VERSION}.json \
    ${PWD}/tasks_kogpt/result/full/semi_auto_eval/selected_fus.top_k.json \
    ${TOP_K}

python ${DATASET_DIR_PATH}/convert.py \
    ${DATASET_DIR_PATH}/raw/human_annotation.test.txt \
    ${DATASET_DIR_PATH}/fewshot/test.k0.jsonl \
    ${DATASET_DIR_PATH}/fewshot/meta.test.jsonl \
    ${PWD}/tasks_kogpt/result/full/semi_auto_eval/selected_fus.top_k.json

rm -rf /home/ubuntu/.cache/huggingface

source tasks_kogpt/_args_gpt3_${MODEL_SIZE}.sh

FEWSHOT_K=1
EVAL_PRETRAINED_CHECKPOINT=${PWD}/checkpoints/dialogue_${MODEL_SIZE}.${DATA_VERSION}
VALID_DATA=${DATASET_DIR_PATH}/fewshot/test.k0.jsonl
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

python ${PWD}/tasks_kogpt/semi_auto_eval/get_score.py \
    --hyp_fn ${PWD}/tasks_kogpt/result/full/semi_auto_eval/full.predict.jsonl \
    --ref_fn ${DATASET_DIR_PATH}/fewshot/meta.test.jsonl

python ${PWD}/tasks_kogpt/semi_auto_eval/agg.py \
    ${PWD}/tasks_kogpt/result/full/semi_auto_eval/full.predict.jsonl \
    ${DATASET_DIR_PATH}/fewshot/test.k0.jsonl \
    ${DATASET_DIR_PATH}/fewshot/meta.test.jsonl \
    ${PWD}/tasks_kogpt/result/full/semi_auto_eval/agg.json
