#!/bin/bash
# Please run this script at the project root
PWD=$(pwd)
MODEL_SIZE=18B

if [ -f tasks_kogpt/_args_gpt3_${MODEL_SIZE}.sh ]; then
    source tasks_kogpt/_args_gpt3_${MODEL_SIZE}.sh
fi

# Change PREFIX to ppl test dataset path
PREFIX="/t2slurm/dataset/2021.7.23/BIN/test" 
CORPUS=("ai_hub_en_ko_parallel"
    "brunch"
    "daum_100"
    "everyone_corpus_newspaper"
    "everyone_corpus_spoken"
    "everyone_corpus_web"
    "everyone_corpus_written"
    "ko_poem"
    "ko_wiki"
    "kpfnews"
    "marketing_mms"
    "money_today"
    "namu_wiki"
    "naver_100_v2"
    "naver_blog"
    "naver_news"
    "nugu_emotional_chitchatdb"
    "nugu_encyclopedia"
    "os1_ko_blog"
    "os1_ko_cafe"
    "os1_ko_council"
    "os1_ko_dic"
    "os1_ko_ebook"
    "os1_ko_expert"
    "os1_ko_kin"
    "os1_ko_magazine"
    "os1_ko_notice"
    "os1_ko_novel"
    "os1_ko_patent"
    "os1_ko_post"
    "os1_ko_rule"
    "os1_ko_speech"
    "os1_ko_term"
    "os1_ko_thesis")

#PPL Evaluation for all corpus
echo "=================="
echo "= PPL EVALUATION ="
echo "=================="
echo "MODEL_SIZE: $MODEL_SIZE, DATA_VERSION: $DATA_VERSION"
MICRO_BATCH_SIZE=20
for VALID_DATA in ${CORPUS[@]};
do
    VALID_DATA_PATH="$PREFIX/${VALID_DATA}"
    echo "PPL EVALUATION CORPUS : $VALID_DATA"
    echo "PPL EVALUATION CORPUS PATH: $VALID_DATA_PATH"
    python -m torch.distributed.launch $EVAL_DISTRIBUTED_ARGS tasks_kogpt/main.py \
    	--task ppl \
        --valid-data $VALID_DATA_PATH \
        --data-impl mmap \
        --log-interval 5 \
        --micro-batch-size $MICRO_BATCH_SIZE \
        $EVAL_MODEL_ARGS
done
