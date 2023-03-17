PREFIX=/t1data/project/dataset/2022.3.2/BIN
CORPUS=( "dialogue" "ko_aihub_book_mrc" "ko_aihub_book_summary" "ko_aihub_dialect" "ko_aihub_doc_summary" "ko_aihub_enko_parallel" "ko_aihub_enko_social" "ko_aihub_enko_tech" "ko_aihub_expertise" "ko_aihub_koja" "ko_aihub_paper_summary" "ko_aihub_reading" "ko_aihub_translation_expertise" "ko_aihub_voice_conference" "ko_aihub_voice_lecture" "ko_everyonecorpus_news_paper" "ko_everyonecorpus_spoken" "ko_everyonecorpus_web" "ko_everyonecorpus_written" "ko_os1_analysis" "ko_os1_asking" "ko_os1_bid" "ko_os1_blog" "ko_os1_book" "ko_os1_cafe" "ko_os1_caption" "ko_os1_council" "ko_os1_dic" "ko_os1_ebook" "ko_os1_education" "ko_os1_expert" "ko_os1_interview" "ko_os1_kin" "ko_os1_magazine" "ko_os1_news" "ko_os1_notice" "ko_os1_novel" "ko_os1_patent" "ko_os1_post" "ko_os1_report" "ko_os1_review" "ko_os1_rule" "ko_os1_speech" "ko_os1_term" "ko_os1_thesis" "ko_sec_communities" "ko_skt_blog_brunch" "ko_skt_blog_naver" "ko_skt_encyclopedia" "ko_skt_encyclopedia_daum" "ko_skt_encyclopedia_naver_v2" "ko_skt_mms_marketing" "ko_skt_news_irqa" "ko_skt_news_moneytoday" "ko_skt_news_naver" "ko_skt_poem" "ko_skt_report_arra" "ko_skt_wiki_namu" "ko_skt_wiki_wikipedia" )
for ((idx=0; idx<${#CORPUS[@]}; ++idx)); do
    declare TRAIN_DATASET_$idx="$PREFIX/train/${CORPUS[idx]}"
    declare TEST_DATASET_$idx="$PREFIX/test/${CORPUS[idx]}"
done

TRAIN_DATASET_PATH="\
    0.004528    ${TRAIN_DATASET_0} \
    0.000484    ${TRAIN_DATASET_1} \
    0.000274    ${TRAIN_DATASET_2} \
    0.000950    ${TRAIN_DATASET_3} \
    0.000531    ${TRAIN_DATASET_4} \
    0.001600    ${TRAIN_DATASET_5} \
    0.000311    ${TRAIN_DATASET_6} \
    0.000430    ${TRAIN_DATASET_7} \
    0.000947    ${TRAIN_DATASET_8} \
    0.001143    ${TRAIN_DATASET_9} \
    0.010870    ${TRAIN_DATASET_10} \
    0.000206    ${TRAIN_DATASET_11} \
    0.001059    ${TRAIN_DATASET_12} \
    0.000497    ${TRAIN_DATASET_13} \
    0.000698    ${TRAIN_DATASET_14} \
    0.015601    ${TRAIN_DATASET_15} \
    0.003147    ${TRAIN_DATASET_16} \
    0.000517    ${TRAIN_DATASET_17} \
    0.010754    ${TRAIN_DATASET_18} \
    0.000791    ${TRAIN_DATASET_19} \
    0.000518    ${TRAIN_DATASET_20} \
    0.054544    ${TRAIN_DATASET_21} \
    0.458324    ${TRAIN_DATASET_22} \
    0.002860    ${TRAIN_DATASET_23} \
    0.002420    ${TRAIN_DATASET_24} \
    0.001301    ${TRAIN_DATASET_25} \
    0.030587    ${TRAIN_DATASET_26} \
    0.000741    ${TRAIN_DATASET_27} \
    0.001318    ${TRAIN_DATASET_28} \
    0.000838    ${TRAIN_DATASET_29} \
    0.010047    ${TRAIN_DATASET_30} \
    0.000316    ${TRAIN_DATASET_31} \
    0.011428    ${TRAIN_DATASET_32} \
    0.006141    ${TRAIN_DATASET_33} \
    0.050688    ${TRAIN_DATASET_34} \
    0.000825    ${TRAIN_DATASET_35} \
    0.026819    ${TRAIN_DATASET_36} \
    0.015824    ${TRAIN_DATASET_37} \
    0.000880    ${TRAIN_DATASET_38} \
    0.021672    ${TRAIN_DATASET_39} \
    0.001611    ${TRAIN_DATASET_40} \
    0.000074    ${TRAIN_DATASET_41} \
    0.000229    ${TRAIN_DATASET_42} \
    0.000046    ${TRAIN_DATASET_43} \
    0.049049    ${TRAIN_DATASET_44} \
    0.002869    ${TRAIN_DATASET_45} \
    0.009494    ${TRAIN_DATASET_46} \
    0.086296    ${TRAIN_DATASET_47} \
    0.000326    ${TRAIN_DATASET_48} \
    0.001201    ${TRAIN_DATASET_49} \
    0.010394    ${TRAIN_DATASET_50} \
    0.000055    ${TRAIN_DATASET_51} \
    0.000119    ${TRAIN_DATASET_52} \
    0.000096    ${TRAIN_DATASET_53} \
    0.080662    ${TRAIN_DATASET_54} \
    0.000200    ${TRAIN_DATASET_55} \
    0.000125    ${TRAIN_DATASET_56} \
    0.004134    ${TRAIN_DATASET_57} \
    0.004117    ${TRAIN_DATASET_58} "

PPL_DATASET_PATH="${TEST_DATASET_0} ${TEST_DATASET_1} ${TEST_DATASET_2} ${TEST_DATASET_3} ${TEST_DATASET_4} ${TEST_DATASET_5} ${TEST_DATASET_6} ${TEST_DATASET_7} ${TEST_DATASET_8} ${TEST_DATASET_9} ${TEST_DATASET_10} ${TEST_DATASET_11} ${TEST_DATASET_12} ${TEST_DATASET_13} ${TEST_DATASET_14} ${TEST_DATASET_15} ${TEST_DATASET_16} ${TEST_DATASET_17} ${TEST_DATASET_18} ${TEST_DATASET_19} ${TEST_DATASET_20} ${TEST_DATASET_21} ${TEST_DATASET_22} ${TEST_DATASET_23} ${TEST_DATASET_24} ${TEST_DATASET_25} ${TEST_DATASET_26} ${TEST_DATASET_27} ${TEST_DATASET_28} ${TEST_DATASET_29} ${TEST_DATASET_30} ${TEST_DATASET_31} ${TEST_DATASET_32} ${TEST_DATASET_33} ${TEST_DATASET_34} ${TEST_DATASET_35} ${TEST_DATASET_36} ${TEST_DATASET_37} ${TEST_DATASET_38} ${TEST_DATASET_39} ${TEST_DATASET_40} ${TEST_DATASET_41} ${TEST_DATASET_42} ${TEST_DATASET_43} ${TEST_DATASET_44} ${TEST_DATASET_45} ${TEST_DATASET_46} ${TEST_DATASET_47} ${TEST_DATASET_48} ${TEST_DATASET_49} ${TEST_DATASET_50} ${TEST_DATASET_51} ${TEST_DATASET_52} ${TEST_DATASET_53} ${TEST_DATASET_54} ${TEST_DATASET_55} ${TEST_DATASET_56} ${TEST_DATASET_57} ${TEST_DATASET_58}"
