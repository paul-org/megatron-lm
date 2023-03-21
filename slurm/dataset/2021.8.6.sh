PREFIX=/t1data/project/dataset/2021.8.6/BIN
CORPUS=( "ko_aihub_book_mrc" "ko_aihub_book_summary" "ko_aihub_comm_summary" "ko_aihub_conversation_emotional" "ko_aihub_dialect" "ko_aihub_doc_summary" "ko_aihub_enko_parallel" "ko_aihub_enko_social" "ko_aihub_enko_tech" "ko_aihub_expertise" "ko_aihub_koja" "ko_aihub_paper_summary" "ko_aihub_sns" "ko_aihub_translation_expertise" "ko_aihub_voice_conference" "ko_aihub_voice_lecture" "ko_everyonecorpus_news_paper" "ko_everyonecorpus_spoken" "ko_everyonecorpus_web" "ko_everyonecorpus_written" "ko_os1_bid" "ko_os1_blog" "ko_os1_cafe" "ko_os1_council" "ko_os1_dic" "ko_os1_ebook" "ko_os1_expert" "ko_os1_kin" "ko_os1_magazine" "ko_os1_news" "ko_os1_notice" "ko_os1_novel" "ko_os1_patent" "ko_os1_post" "ko_os1_report" "ko_os1_rule" "ko_os1_speech" "ko_os1_term" "ko_os1_thesis" "ko_sec_communities" "ko_skt_blog_brunch" "ko_skt_blog_naver" "ko_skt_conversation" "ko_skt_conversation_emotional" "ko_skt_encyclopedia" "ko_skt_encyclopedia_daum" "ko_skt_encyclopedia_naver_v2" "ko_skt_mms_marketing" "ko_skt_news_moneytoday" "ko_skt_news_naver" "ko_skt_poem" "ko_skt_report_arra" "ko_skt_wiki_namu" "ko_skt_wiki_wikipedia" )
for ((idx=0; idx<${#CORPUS[@]}; ++idx)); do
    declare TRAIN_DATASET_$idx="$PREFIX/train/${CORPUS[idx]}"
    declare TEST_DATASET_$idx="$PREFIX/test/${CORPUS[idx]}"
done

TRAIN_DATASET_PATH="\
    0.001162    ${TRAIN_DATASET_0} \
    0.000519    ${TRAIN_DATASET_1} \
    0.000607    ${TRAIN_DATASET_2} \
    0.000105    ${TRAIN_DATASET_3} \
    0.001750    ${TRAIN_DATASET_4} \
    0.002077    ${TRAIN_DATASET_5} \
    0.003184    ${TRAIN_DATASET_6} \
    0.000624    ${TRAIN_DATASET_7} \
    0.000868    ${TRAIN_DATASET_8} \
    0.001786    ${TRAIN_DATASET_9} \
    0.001039    ${TRAIN_DATASET_10} \
    0.020948    ${TRAIN_DATASET_11} \
    0.002703    ${TRAIN_DATASET_12} \
    0.002101    ${TRAIN_DATASET_13} \
    0.000616    ${TRAIN_DATASET_14} \
    0.000872    ${TRAIN_DATASET_15} \
    0.030250    ${TRAIN_DATASET_16} \
    0.006043    ${TRAIN_DATASET_17} \
    0.001011    ${TRAIN_DATASET_18} \
    0.020391    ${TRAIN_DATASET_19} \
    0.076433    ${TRAIN_DATASET_20} \
    0.116743    ${TRAIN_DATASET_21} \
    0.004957    ${TRAIN_DATASET_22} \
    0.057263    ${TRAIN_DATASET_23} \
    0.002741    ${TRAIN_DATASET_24} \
    0.002514    ${TRAIN_DATASET_25} \
    0.027987    ${TRAIN_DATASET_26} \
    0.006950    ${TRAIN_DATASET_27} \
    0.012066    ${TRAIN_DATASET_28} \
    0.081222    ${TRAIN_DATASET_29} \
    0.003433    ${TRAIN_DATASET_30} \
    0.044544    ${TRAIN_DATASET_31} \
    0.071361    ${TRAIN_DATASET_32} \
    0.001767    ${TRAIN_DATASET_33} \
    0.082272    ${TRAIN_DATASET_34} \
    0.000350    ${TRAIN_DATASET_35} \
    0.000367    ${TRAIN_DATASET_36} \
    0.000087    ${TRAIN_DATASET_37} \
    0.056029    ${TRAIN_DATASET_38} \
    0.005543    ${TRAIN_DATASET_39} \
    0.018096    ${TRAIN_DATASET_40} \
    0.093387    ${TRAIN_DATASET_41} \
    0.000075    ${TRAIN_DATASET_42} \
    0.017040    ${TRAIN_DATASET_43} \
    0.000669    ${TRAIN_DATASET_44} \
    0.002220    ${TRAIN_DATASET_45} \
    0.020677    ${TRAIN_DATASET_46} \
    0.000119    ${TRAIN_DATASET_47} \
    0.000192    ${TRAIN_DATASET_48} \
    0.078130    ${TRAIN_DATASET_49} \
    0.000386    ${TRAIN_DATASET_50} \
    0.000237    ${TRAIN_DATASET_51} \
    0.007738    ${TRAIN_DATASET_52} \
    0.007752    ${TRAIN_DATASET_53} "

PPL_DATASET_PATH="${TEST_DATASET_0} ${TEST_DATASET_1} ${TEST_DATASET_2} ${TEST_DATASET_3} ${TEST_DATASET_4} ${TEST_DATASET_5} ${TEST_DATASET_6} ${TEST_DATASET_7} ${TEST_DATASET_8} ${TEST_DATASET_9} ${TEST_DATASET_10} ${TEST_DATASET_11} ${TEST_DATASET_12} ${TEST_DATASET_13} ${TEST_DATASET_14} ${TEST_DATASET_15} ${TEST_DATASET_16} ${TEST_DATASET_17} ${TEST_DATASET_18} ${TEST_DATASET_19} ${TEST_DATASET_20} ${TEST_DATASET_21} ${TEST_DATASET_22} ${TEST_DATASET_23} ${TEST_DATASET_24} ${TEST_DATASET_25} ${TEST_DATASET_26} ${TEST_DATASET_27} ${TEST_DATASET_28} ${TEST_DATASET_29} ${TEST_DATASET_30} ${TEST_DATASET_31} ${TEST_DATASET_32} ${TEST_DATASET_33} ${TEST_DATASET_34} ${TEST_DATASET_35} ${TEST_DATASET_36} ${TEST_DATASET_37} ${TEST_DATASET_38} ${TEST_DATASET_39} ${TEST_DATASET_40} ${TEST_DATASET_41} ${TEST_DATASET_42} ${TEST_DATASET_43} ${TEST_DATASET_44} ${TEST_DATASET_45} ${TEST_DATASET_46} ${TEST_DATASET_47} ${TEST_DATASET_48} ${TEST_DATASET_49} ${TEST_DATASET_50} ${TEST_DATASET_51} ${TEST_DATASET_52} ${TEST_DATASET_53}"
