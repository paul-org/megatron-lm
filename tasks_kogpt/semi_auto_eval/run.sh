MODEL_SIZE=$1
DATA_VERSION=$2
TASK=semi_auto_eval

python ${PWD}/../subtask-dataset/semi_auto_eval/fewshot/convert.py \
    ${PWD}/../subtask-dataset/semi_auto_eval/raw/human_annotation.txt \
    ${PWD}/../subtask-dataset/semi_auto_eval/fewshot/test.k0.jsonl \
    ${PWD}/../subtask-dataset/semi_auto_eval/fewshot/meta.jsonl \
    ${PWD}/../subtask-dataset/semi_auto_eval/raw/followup_utterance.json
rm -rf $HOME/.cache/huggingface

source tasks_kogpt/_args_gpt3_${MODEL_SIZE}.sh

FEWSHOT_K=1
EVAL_PRETRAINED_CHECKPOINT=${PWD}/checkpoints/dialogue_${MODEL_SIZE}.${DATA_VERSION}/pp_merged
VALID_DATA=${PWD}/../subtask-dataset/semi_auto_eval/fewshot/test.k0.jsonl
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
    $EVAL_MODEL_ARGS \
    --pretrained-checkpoint $EVAL_PRETRAINED_CHECKPOINT

python ${PWD}/tasks_kogpt/semi_auto_eval/get_score.py \
    --hyp_fn ./tasks_kogpt/result/full/semi_auto_eval/full.predict.jsonl \
    --ref_fn ${PWD}/../subtask-dataset/semi_auto_eval/fewshot/meta.jsonl

python ${PWD}/tasks_kogpt/semi_auto_eval/agg.py \
    ${PWD}/tasks_kogpt/result/full/semi_auto_eval/full.predict.jsonl \
    ${PWD}/../subtask-dataset/semi_auto_eval/fewshot/test.k0.jsonl \
    ${PWD}/../subtask-dataset/semi_auto_eval/fewshot/meta.jsonl \
    ${PWD}/tasks_kogpt/result/full/semi_auto_eval/agg.json
