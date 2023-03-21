PREFIX=/t1data/project/dataset/2021.11.18/BIN
CORPUS=( "ko_aihub_book_mrc" "ko_aihub_book_summary" "ko_aihub_comm_summary" "ko_aihub_conversation_emotional" "ko_aihub_dialect" "ko_aihub_doc_summary" "ko_aihub_enko_parallel" "ko_aihub_enko_social" "ko_aihub_enko_tech" "ko_aihub_expertise" "ko_aihub_koja" "ko_aihub_paper_summary" "ko_aihub_reading" "ko_aihub_sns" "ko_aihub_translation_expertise" "ko_aihub_voice_conference" "ko_aihub_voice_lecture" "ko_everyonecorpus_news_paper" "ko_everyonecorpus_spoken" "ko_everyonecorpus_web" "ko_everyonecorpus_written" "ko_os1_analysis" "ko_os1_bid" "ko_os1_blog" "ko_os1_book" "ko_os1_cafe" "ko_os1_council" "ko_os1_dailydialogue" "ko_os1_dic" "ko_os1_ebook" "ko_os1_expert" "ko_os1_interview" "ko_os1_kin" "ko_os1_magazine" "ko_os1_news" "ko_os1_notice" "ko_os1_novel" "ko_os1_patent" "ko_os1_post" "ko_os1_report" "ko_os1_review" "ko_os1_rule" "ko_os1_speech" "ko_os1_term" "ko_os1_thesis" "ko_os2_botdialogue" "ko_os2_dailydialogue" "ko_os2_empatheticdialogue" "ko_os2_knowledgedialogue" "ko_os2_personadialogue" "ko_sec_communities" "ko_skt_blog_brunch" "ko_skt_blog_naver" "ko_skt_conversation_emotional" "ko_skt_encyclopedia" "ko_skt_encyclopedia_daum" "ko_skt_encyclopedia_naver_v2" "ko_skt_mms_marketing" "ko_skt_news_irqa" "ko_skt_news_moneytoday" "ko_skt_news_naver" "ko_skt_poem" "ko_skt_report_arra" "ko_skt_wiki_namu" "ko_skt_wiki_wikipedia" )
for ((idx=0; idx<${#CORPUS[@]}; ++idx)); do
    declare TRAIN_DATASET_$idx="$PREFIX/train/${CORPUS[idx]}"
    declare TEST_DATASET_$idx="$PREFIX/test/${CORPUS[idx]}"
done

TRAIN_DATASET_PATH="\
    0.000568        ${TRAIN_DATASET_0} \
    0.000321        ${TRAIN_DATASET_1} \
    0.000388        ${TRAIN_DATASET_2} \
    0.000058        ${TRAIN_DATASET_3} \
    0.001123        ${TRAIN_DATASET_4} \
    0.000629        ${TRAIN_DATASET_5} \
    0.001873        ${TRAIN_DATASET_6} \
    0.000364        ${TRAIN_DATASET_7} \
    0.000503        ${TRAIN_DATASET_8} \
    0.001112        ${TRAIN_DATASET_9} \
    0.001337        ${TRAIN_DATASET_10} \
    0.012755        ${TRAIN_DATASET_11} \
    0.000237        ${TRAIN_DATASET_12} \
    0.001726        ${TRAIN_DATASET_13} \
    0.001240        ${TRAIN_DATASET_14} \
    0.000587        ${TRAIN_DATASET_15} \
    0.000824        ${TRAIN_DATASET_16} \
    0.018128        ${TRAIN_DATASET_17} \
    0.003717        ${TRAIN_DATASET_18} \
    0.000610        ${TRAIN_DATASET_19} \
    0.012725        ${TRAIN_DATASET_20} \
    0.000157        ${TRAIN_DATASET_21} \
    0.076781        ${TRAIN_DATASET_22} \
    0.351008        ${TRAIN_DATASET_23} \
    0.003358        ${TRAIN_DATASET_24} \
    0.002876        ${TRAIN_DATASET_25} \
    0.035885        ${TRAIN_DATASET_26} \
    0.000094        ${TRAIN_DATASET_27} \
    0.001234        ${TRAIN_DATASET_28} \
    0.001568        ${TRAIN_DATASET_29} \
    0.013900        ${TRAIN_DATASET_30} \
    0.000048        ${TRAIN_DATASET_31} \
    0.006769        ${TRAIN_DATASET_32} \
    0.007145        ${TRAIN_DATASET_33} \
    0.055618        ${TRAIN_DATASET_34} \
    0.000998        ${TRAIN_DATASET_35} \
    0.027679        ${TRAIN_DATASET_36} \
    0.018510        ${TRAIN_DATASET_37} \
    0.001045        ${TRAIN_DATASET_38} \
    0.025408        ${TRAIN_DATASET_39} \
    0.001969        ${TRAIN_DATASET_40} \
    0.000101        ${TRAIN_DATASET_41} \
    0.000273        ${TRAIN_DATASET_42} \
    0.000053        ${TRAIN_DATASET_43} \
    0.056546        ${TRAIN_DATASET_44} \
    0.000035        ${TRAIN_DATASET_45} \
    0.000294        ${TRAIN_DATASET_46} \
    0.000041        ${TRAIN_DATASET_47} \
    0.000010        ${TRAIN_DATASET_48} \
    0.000083        ${TRAIN_DATASET_49} \
    0.003359        ${TRAIN_DATASET_50} \
    0.011147        ${TRAIN_DATASET_51} \
    0.103683        ${TRAIN_DATASET_52} \
    0.011948        ${TRAIN_DATASET_53} \
    0.000382        ${TRAIN_DATASET_54} \
    0.001333        ${TRAIN_DATASET_55} \
    0.012701        ${TRAIN_DATASET_56} \
    0.000066        ${TRAIN_DATASET_57} \
    0.000122        ${TRAIN_DATASET_58} \
    0.000115        ${TRAIN_DATASET_59} \
    0.094780        ${TRAIN_DATASET_60} \
    0.000238        ${TRAIN_DATASET_61} \
    0.000147        ${TRAIN_DATASET_62} \
    0.004840        ${TRAIN_DATASET_63} \
    0.004826        ${TRAIN_DATASET_64} "
