PREFIX="/t2slurm/dataset/2021.6.23/BIN"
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
    "os1_ko_dic"
    "os1_ko_expert"
    "os1_ko_magazine"
    "os1_ko_notice"
    "os1_ko_post"
    "os1_ko_thesis")

for ((idx = 0; idx < ${#CORPUS[@]}; ++idx)); do
    declare TRAIN_DATASET_$idx="$PREFIX/train/${CORPUS[idx]}_text_document"
    declare TEST_DATASET_$idx="$PREFIX/test/${CORPUS[idx]}_text_document"
done

TRAIN_DATASET_PATH="0.0066 ${TRAIN_DATASET_0} \
    0.0336 ${TRAIN_DATASET_1} \
    0.0049 ${TRAIN_DATASET_2} \
    0.0597 ${TRAIN_DATASET_3} \
    0.0033 ${TRAIN_DATASET_4} \
    0.002  ${TRAIN_DATASET_5} \
    0.0363 ${TRAIN_DATASET_6} \
    0.0007 ${TRAIN_DATASET_7} \
    0.0146 ${TRAIN_DATASET_8} \
    0.0192 ${TRAIN_DATASET_9} \
    0.0003 ${TRAIN_DATASET_10} \
    0.0004 ${TRAIN_DATASET_11} \
    0.014  ${TRAIN_DATASET_12} \
    0.0409 ${TRAIN_DATASET_13} \
    0.2688 ${TRAIN_DATASET_14} \
    0.1425 ${TRAIN_DATASET_15} \
    0.0271 ${TRAIN_DATASET_16} \
    0.0012 ${TRAIN_DATASET_17} \
    0.1076 ${TRAIN_DATASET_18} \
    0.006  ${TRAIN_DATASET_19} \
    0.0583 ${TRAIN_DATASET_20} \
    0.0219 ${TRAIN_DATASET_21} \
    0.0072 ${TRAIN_DATASET_22} \
    0.0039 ${TRAIN_DATASET_23} \
    0.1188 ${TRAIN_DATASET_24}"

PPL_DATASET_PATH="${TEST_DATASET_0} \
                ${TEST_DATASET_1} \
                ${TEST_DATASET_2} \
                ${TEST_DATASET_3} \
                ${TEST_DATASET_4} \
                ${TEST_DATASET_5} \
                ${TEST_DATASET_6} \
                ${TEST_DATASET_7} \
                ${TEST_DATASET_8} \
                ${TEST_DATASET_9} \
                ${TEST_DATASET_10} \
                ${TEST_DATASET_11} \
                ${TEST_DATASET_12} \
                ${TEST_DATASET_13} \
                ${TEST_DATASET_14} \
                ${TEST_DATASET_15} \
                ${TEST_DATASET_16} \
                ${TEST_DATASET_17} \
                ${TEST_DATASET_18} \
                ${TEST_DATASET_19} \
                ${TEST_DATASET_20} \
                ${TEST_DATASET_21} \
                ${TEST_DATASET_22} \
                ${TEST_DATASET_23} \
                ${TEST_DATASET_24} \
                ${TEST_DATASET_25}"
