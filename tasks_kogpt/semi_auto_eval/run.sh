MODEL_SIZE=$1

python ${PWD}/../subtask-dataset/semi_auto_eval/fewshot/convert.py \
    ${PWD}/../subtask-dataset/semi_auto_eval/raw/human_annotation.txt \
    ${PWD}/../subtask-dataset/semi_auto_eval/fewshot/test.k1.jsonl \
    ${PWD}/../subtask-dataset/semi_auto_eval/fewshot/meta.jsonl \
    ${PWD}/../subtask-dataset/semi_auto_eval/raw/followup_utterance.json
rm -rf /home/ubuntu/.cache/huggingface

source "$PWD/tasks_kogpt/_args_gpt3.sh"

TASK=semi_auto_eval
FEWSHOT_K=1
EVAL_PRETRAINED_CHECKPOINT=${PWD}/checkpoints/dialogue_18B.1404/pp_merged
VALID_DATA=${PWD}/../subtask-dataset/semi_auto_eval/fewshot/test.k1.jsonl
VALID_PREDICT_FILE=${PWD}/tasks_kogpt/result/full/semi_auto_eval/predict.jsonl
VALID_METRIC_FILE=${PWD}/tasks_kogpt/result/full/semi_auto_eval/metric.tsv

EVAL_MODEL_ARGS="\
    --pretrained-checkpoint $EVAL_PRETRAINED_CHECKPOINT \
    --tensor-model-parallel-size $EVAL_TP \
    --pipeline-model-parallel-size $EVAL_PP \
    --tokenizer-type KoGPTTokenizer \
    --tokenizer-file $PWD/tokenizer/kogpt2.5.0_tokenizer-51200.json \
    --num-layers 40 \
    --hidden-size 6144 \
    --num-attention-heads 48 \
    --seq-length 1024 \
    --max-position-embeddings 1024 \
    --activations-checkpoint-method uniform \
    --no-load-optim \
    --no-load-rng \
    --fp16"

python -m torch.distributed.launch $EVAL_DISTRIBUTED_ARGS tasks_kogpt/main.py \
    --task ${TASK} \
    --fewshot \
    --fewshot-k $FEWSHOT_K \
    --valid-data $VALID_DATA \
    --valid-predict-file $VALID_PREDICT_FILE \
    --valid-metric-file $VALID_METRIC_FILE \
    --micro-batch-size $MICRO_BATCH_SIZE \
    $EVAL_MODEL_ARGS

python ./tasks_kogpt/semi_auto_eval/get_score.py \
    --hyp_fn ./tasks_kogpt/result/full/semi_auto_eval/full.predict.jsonl \
    --ref_fn ${PWD}/../subtask-dataset/semi_auto_eval/fewshot/meta.jsonl
