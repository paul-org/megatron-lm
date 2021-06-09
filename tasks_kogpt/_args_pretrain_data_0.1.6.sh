PREFIX="/skt-lsl-apne2/data/corpus_GPT2.5/BIN"
CORPUS=( "daum_100" "everyone_corpus_spoken" "everyone_corpus_web" "everyone_corpus_written" "ko_petitions" "ko_wiki" \
          "namuwiki" "naver_100" "naver_news_culture" "naver_news_economy" "naver_news_politics" "naver_news_science" "naver_news_society" "naver_news_world" )
for ((idx=0; idx<${#CORPUS[@]}; ++idx)); do
    declare TRAIN_DATASET_$idx="$PREFIX/train/${CORPUS[idx]}.train_text_document"
    declare TEST_DATASET_$idx="$PREFIX/test/${CORPUS[idx]}.test_text_document"
done

TRAIN_DATASET_PATH="3 ${TRAIN_DATASET_0} 2 ${TRAIN_DATASET_1} 1 ${TRAIN_DATASET_2} 2 ${TRAIN_DATASET_3} 1 ${TRAIN_DATASET_4} 3 ${TRAIN_DATASET_5} \
                    1 ${TRAIN_DATASET_6} 3 ${TRAIN_DATASET_7} 2 ${TRAIN_DATASET_8} 2 ${TRAIN_DATASET_9} 2 ${TRAIN_DATASET_10} 2 ${TRAIN_DATASET_11} 2 ${TRAIN_DATASET_12} 2 ${TRAIN_DATASET_13}"
PPL_DATASET_PATH="${TEST_DATASET_0} ${TEST_DATASET_1} ${TEST_DATASET_2} ${TEST_DATASET_3} ${TEST_DATASET_4} ${TEST_DATASET_5} \
                ${TEST_DATASET_6} ${TEST_DATASET_7} ${TEST_DATASET_8} ${TEST_DATASET_9}"
