PREFIX="/t2slurm/dataset/2021.6.28/BIN"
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

for ((idx = 0; idx < ${#CORPUS[@]}; ++idx)); do
    declare TRAIN_DATASET_$idx="$PREFIX/train/${CORPUS[idx]}_text_document"
    declare TEST_DATASET_$idx="$PREFIX/test/${CORPUS[idx]}_text_document"
done

TRAIN_DATASET_PATH="0.0046 ${TRAIN_DATASET_0} \
                    0.0256 ${TRAIN_DATASET_1} \
                    0.0034 ${TRAIN_DATASET_2} \
                    0.0421 ${TRAIN_DATASET_3} \
                    0.0046 ${TRAIN_DATASET_4} \
                    0.0014 ${TRAIN_DATASET_5} \
                    0.0253 ${TRAIN_DATASET_6} \
                    0.0005 ${TRAIN_DATASET_7} \
                    0.0101 ${TRAIN_DATASET_8} \
                    0.0133 ${TRAIN_DATASET_9} \
                    0.0002 ${TRAIN_DATASET_10} \
                    0.0003 ${TRAIN_DATASET_11} \
                    0.0097 ${TRAIN_DATASET_12} \
                    0.0391 ${TRAIN_DATASET_13} \
                    0.204  ${TRAIN_DATASET_14} \
                    0.1068 ${TRAIN_DATASET_15} \
                    0.0188 ${TRAIN_DATASET_16} \
                    0.0008 ${TRAIN_DATASET_17} \
                    0.0796 ${TRAIN_DATASET_18} \
                    0.0002 ${TRAIN_DATASET_19} \
                    0.0812 ${TRAIN_DATASET_20} \
                    0.0042 ${TRAIN_DATASET_21} \
                    0.0032 ${TRAIN_DATASET_22} \
                    0.0431 ${TRAIN_DATASET_23} \
                    0.0092 ${TRAIN_DATASET_24} \
                    0.0154 ${TRAIN_DATASET_25} \
                    0.0051 ${TRAIN_DATASET_26} \
                    0.0552 ${TRAIN_DATASET_27} \
                    0.1011 ${TRAIN_DATASET_28} \
                    0.0027 ${TRAIN_DATASET_29} \
                    0.0005 ${TRAIN_DATASET_30} \
                    0.0005 ${TRAIN_DATASET_31} \
                    0.0002 ${TRAIN_DATASET_32} \
                    0.0881 ${TRAIN_DATASET_33}"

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
                ${TEST_DATASET_25} \
                ${TEST_DATASET_26} \
                ${TEST_DATASET_27} \
                ${TEST_DATASET_28} \
                ${TEST_DATASET_29} \
                ${TEST_DATASET_30} \
                ${TEST_DATASET_31} \
                ${TEST_DATASET_32} \
                ${TEST_DATASET_33}"
