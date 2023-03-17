PREFIX=/t1data/project/dataset/2022.7.29/BIN
CORPUS=( "ko_aihub_book_mrc" "ko_aihub_book_summary" "ko_aihub_comm_summary" "ko_aihub_conversation_emotional" "ko_aihub_dialect" "ko_aihub_doc_summary" "ko_aihub_enko_parallel" "ko_aihub_enko_social" "ko_aihub_enko_tech" "ko_aihub_expertise" "ko_aihub_koja" "ko_aihub_paper_summary" "ko_aihub_reading" "ko_aihub_sns" "ko_aihub_translation_expertise" "ko_aihub_voice_conference" "ko_aihub_voice_lecture" "ko_everyonecorpus_news_paper" "ko_everyonecorpus_spoken" "ko_everyonecorpus_web" "ko_everyonecorpus_written" "ko_os1_analysis" "ko_os1_asking" "ko_os1_bid" "ko_os1_blog" "ko_os1_book" "ko_os1_cafe" "ko_os1_caption" "ko_os1_council" "ko_os1_dailydialogue" "ko_os1_dic" "ko_os1_ebook" "ko_os1_education" "ko_os1_expert" "ko_os1_interview" "ko_os1_kin" "ko_os1_magazine" "ko_os1_news" "ko_os1_notice" "ko_os1_novel" "ko_os1_patent" "ko_os1_post" "ko_os1_report" "ko_os1_review" "ko_os1_rule" "ko_os1_speech" "ko_os1_term" "ko_os1_thesis" "ko_os1_wiki" "ko_os2_botdialogue" "ko_os2_dailydialogue" "ko_os2_empatheticdialogue" "ko_os2_knowledgedialogue" "ko_os2_personadialogue" "ko_os4_bid" "ko_os4_blog" "ko_os4_news" "ko_os4_thesis" "ko_sec_communities" "ko_skt_blog_brunch" "ko_skt_blog_naver" "ko_skt_conversation_emotional" "ko_skt_encyclopedia" "ko_skt_encyclopedia_daum" "ko_skt_encyclopedia_naver_v2" "ko_skt_mms_marketing" "ko_skt_news_irqa" "ko_skt_news_naver" "ko_skt_petitions" "ko_skt_poem" "ko_skt_report_arra" "ko_skt_transcripts_youtube" "ko_skt_wiki_namu" "ko_skt_wiki_wikipedia" )
for ((idx=0; idx<${#CORPUS[@]}; ++idx)); do
    declare TRAIN_DATASET_$idx="$PREFIX/train/${CORPUS[idx]}"
    declare TEST_DATASET_$idx="$PREFIX/test/${CORPUS[idx]}"
done

TRAIN_SAMPLES=207209572
LR_DECAY_SAMPLES=176128136
RAMPUP_SAMPLES=8288382

PPL_DATASET_PATH="${TEST_DATASET_0} ${TEST_DATASET_1} ${TEST_DATASET_2} ${TEST_DATASET_3} ${TEST_DATASET_4} ${TEST_DATASET_5} ${TEST_DATASET_6} ${TEST_DATASET_7} ${TEST_DATASET_8} ${TEST_DATASET_9} ${TEST_DATASET_10} ${TEST_DATASET_11} ${TEST_DATASET_12} ${TEST_DATASET_13} ${TEST_DATASET_14} ${TEST_DATASET_15} ${TEST_DATASET_16} ${TEST_DATASET_17} ${TEST_DATASET_18} ${TEST_DATASET_19} ${TEST_DATASET_20} ${TEST_DATASET_21} ${TEST_DATASET_22} ${TEST_DATASET_23} ${TEST_DATASET_24} ${TEST_DATASET_25} ${TEST_DATASET_26} ${TEST_DATASET_27} ${TEST_DATASET_28} ${TEST_DATASET_29} ${TEST_DATASET_30} ${TEST_DATASET_31} ${TEST_DATASET_32} ${TEST_DATASET_33} ${TEST_DATASET_34} ${TEST_DATASET_35} ${TEST_DATASET_36} ${TEST_DATASET_37} ${TEST_DATASET_38} ${TEST_DATASET_39} ${TEST_DATASET_40} ${TEST_DATASET_41} ${TEST_DATASET_42} ${TEST_DATASET_43} ${TEST_DATASET_44} ${TEST_DATASET_45} ${TEST_DATASET_46} ${TEST_DATASET_47} ${TEST_DATASET_48} ${TEST_DATASET_49} ${TEST_DATASET_50} ${TEST_DATASET_51} ${TEST_DATASET_52} ${TEST_DATASET_53} ${TEST_DATASET_54} ${TEST_DATASET_55} ${TEST_DATASET_56} ${TEST_DATASET_57} ${TEST_DATASET_58} ${TEST_DATASET_59} ${TEST_DATASET_60} ${TEST_DATASET_61} ${TEST_DATASET_62} ${TEST_DATASET_63} ${TEST_DATASET_64} ${TEST_DATASET_65} ${TEST_DATASET_66} ${TEST_DATASET_67} ${TEST_DATASET_68} ${TEST_DATASET_69} ${TEST_DATASET_70} ${TEST_DATASET_71} ${TEST_DATASET_72} ${TEST_DATASET_73}"

TRAIN_DATASET_PATH="\
    0.000000        ${TRAIN_DATASET_0} \
    0.000246        ${TRAIN_DATASET_1} \
    0.000297        ${TRAIN_DATASET_2} \
    0.000044        ${TRAIN_DATASET_3} \
    0.000850        ${TRAIN_DATASET_4} \
    0.000475        ${TRAIN_DATASET_5} \
    0.000000        ${TRAIN_DATASET_6} \
    0.000000        ${TRAIN_DATASET_7} \
    0.000000        ${TRAIN_DATASET_8} \
    0.000848        ${TRAIN_DATASET_9} \
    0.000000        ${TRAIN_DATASET_10} \
    0.009732        ${TRAIN_DATASET_11} \
    0.000184        ${TRAIN_DATASET_12} \
    0.001322        ${TRAIN_DATASET_13} \
    0.000000        ${TRAIN_DATASET_14} \
    0.000444        ${TRAIN_DATASET_15} \
    0.000626        ${TRAIN_DATASET_16} \
    0.013861        ${TRAIN_DATASET_17} \
    0.002820        ${TRAIN_DATASET_18} \
    0.000460        ${TRAIN_DATASET_19} \
    0.009639        ${TRAIN_DATASET_20} \
    0.000000        ${TRAIN_DATASET_21} \
    0.000463        ${TRAIN_DATASET_22} \
    0.000000        ${TRAIN_DATASET_23} \
    0.410790        ${TRAIN_DATASET_24} \
    0.002543        ${TRAIN_DATASET_25} \
    0.002160        ${TRAIN_DATASET_26} \
    0.001166        ${TRAIN_DATASET_27} \
    0.000000        ${TRAIN_DATASET_28} \
    0.000079        ${TRAIN_DATASET_29} \
    0.000000        ${TRAIN_DATASET_30} \
    0.001180        ${TRAIN_DATASET_31} \
    0.000000        ${TRAIN_DATASET_32} \
    0.008985        ${TRAIN_DATASET_33} \
    0.000278        ${TRAIN_DATASET_34} \
    0.005121        ${TRAIN_DATASET_35} \
    0.005461        ${TRAIN_DATASET_36} \
    0.045435        ${TRAIN_DATASET_37} \
    0.000000        ${TRAIN_DATASET_38} \
    0.012019        ${TRAIN_DATASET_39} \
    0.000000        ${TRAIN_DATASET_40} \
    0.000788        ${TRAIN_DATASET_41} \
    0.000000        ${TRAIN_DATASET_42} \
    0.001436        ${TRAIN_DATASET_43} \
    0.000000        ${TRAIN_DATASET_44} \
    0.000204        ${TRAIN_DATASET_45} \
    0.000041        ${TRAIN_DATASET_46} \
    0.043960        ${TRAIN_DATASET_47} \
    0.000000        ${TRAIN_DATASET_48} \
    0.000031        ${TRAIN_DATASET_49} \
    0.000242        ${TRAIN_DATASET_50} \
    0.000036        ${TRAIN_DATASET_51} \
    0.000009        ${TRAIN_DATASET_52} \
    0.000067        ${TRAIN_DATASET_53} \
    0.000000        ${TRAIN_DATASET_54} \
    0.222389        ${TRAIN_DATASET_55} \
    0.004889        ${TRAIN_DATASET_56} \
    0.001314        ${TRAIN_DATASET_57} \
    0.002569        ${TRAIN_DATASET_58} \
    0.012691        ${TRAIN_DATASET_59} \
    0.074627        ${TRAIN_DATASET_60} \
    0.006706        ${TRAIN_DATASET_61} \
    0.000292        ${TRAIN_DATASET_62} \
    0.001072        ${TRAIN_DATASET_63} \
    0.009292        ${TRAIN_DATASET_64} \
    0.000049        ${TRAIN_DATASET_65} \
    0.000106        ${TRAIN_DATASET_66} \
    0.071978        ${TRAIN_DATASET_67} \
    0.000000        ${TRAIN_DATASET_68} \
    0.000179        ${TRAIN_DATASET_69} \
    0.000111        ${TRAIN_DATASET_70} \
    0.000000        ${TRAIN_DATASET_71} \
    0.003706        ${TRAIN_DATASET_72} \
    0.003688        ${TRAIN_DATASET_73} \
    "
