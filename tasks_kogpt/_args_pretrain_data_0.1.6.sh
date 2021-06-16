PREFIX="/home/ubuntu/Megatron-LM/dataset/0.1.6/BIN"
CORPUS=( "ai_hub_en_ko_parallel" \
        "brunch" \
        "daum_100" \
        "everyone_corpus_newspaper" \
        "everyone_corpus_spoken" \
        "everyone_corpus_web" \
        "everyone_corpus_written" \
        "ko_poem" \
        "ko_wiki" \
        "kpfnews" \
        "marketing_mms" \
        "money_today" \
        "namu_wiki"  \
        "naver_100_v2"  \
        "naver_blog"  \
        "naver_news"  \
        "nugu_emotional_chitchatdb"  \
        "nugu_encyclopedia" )

for ((idx=0; idx<${#CORPUS[@]}; ++idx)); do
    declare TRAIN_DATASET_$idx="$PREFIX/train/${CORPUS[idx]}_text_document"
    declare TEST_DATASET_$idx="$PREFIX/test/${CORPUS[idx]}_text_document"
done

TRAIN_DATASET_PATH="0.0109 ${TRAIN_DATASET_0} \
                    0.0551 ${TRAIN_DATASET_1} \
                    0.0080 ${TRAIN_DATASET_2} \
                    0.0977 ${TRAIN_DATASET_3} \
                    0.0054 ${TRAIN_DATASET_4} \
                    0.0067 ${TRAIN_DATASET_5} \
                    0.0302 ${TRAIN_DATASET_6} \
                    0.0006 ${TRAIN_DATASET_7} \
                    0.0268 ${TRAIN_DATASET_8} \
                    0.0315 ${TRAIN_DATASET_9} \
                    0.0005 ${TRAIN_DATASET_10} \
                    0.0006 ${TRAIN_DATASET_11} \
                    0.0229 ${TRAIN_DATASET_12} \
                    0.0642 ${TRAIN_DATASET_13} \
                    0.2287 ${TRAIN_DATASET_14} \
                    0.3638 ${TRAIN_DATASET_15} \
                    0.0444 ${TRAIN_DATASET_16} \
                    0.0019 ${TRAIN_DATASET_17}"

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
                ${TEST_DATASET_17}"
