PREFIX=/t1data/project/dataset/2022.10.06/BIN
CORPUS=( "ko_aihub_book_summary" "ko_aihub_comm_summary" "ko_aihub_conversation_emotional" "ko_aihub_dialect" "ko_aihub_doc_summary" "ko_aihub_expertise" "ko_aihub_paper_summary" "ko_aihub_reading" "ko_aihub_sns" "ko_aihub_voice_conference" "ko_aihub_voice_lecture" "ko_everyonecorpus_news_paper" "ko_everyonecorpus_spoken" "ko_everyonecorpus_web" "ko_everyonecorpus_written" "ko_os1_asking" "ko_os1_blog" "ko_os1_book" "ko_os1_cafe" "ko_os1_caption" "ko_os1_dailydialogue" "ko_os1_ebook" "ko_os1_expert" "ko_os1_interview" "ko_os1_kin" "ko_os1_magazine" "ko_os1_news" "ko_os1_novel" "ko_os1_post" "ko_os1_review" "ko_os1_speech" "ko_os1_term" "ko_os1_thesis" "ko_os2_botdialogue" "ko_os2_dailydialogue" "ko_os2_empatheticdialogue" "ko_os2_knowledgedialogue" "ko_os2_personadialogue" "ko_os4_blog" "ko_os4_news" "ko_os4_thesis" "ko_sec_communities" "ko_skt_blog_brunch" "ko_skt_blog_naver" "ko_skt_conversation_emotional" "ko_skt_encyclopedia" "ko_skt_encyclopedia_daum" "ko_skt_encyclopedia_naver_v2" "ko_skt_mms_marketing" "ko_skt_news_irqa" "ko_skt_news_naver" "ko_skt_poem" "ko_skt_report_arra" "ko_skt_wiki_namu" "ko_skt_wiki_wikipedia")

for ((idx=0; idx<${#CORPUS[@]}; ++idx)); do
    declare TRAIN_DATASET_$idx="$PREFIX/train/${CORPUS[idx]}"
    declare TEST_DATASET_$idx="$PREFIX/test/${CORPUS[idx]}"
done

TRAIN_SAMPLES=218588778
LR_DECAY_SAMPLES=185800461
RAMPUP_SAMPLES=8743551

PPL_DATASET_PATH="${TEST_DATASET_0} ${TEST_DATASET_1} ${TEST_DATASET_2} ${TEST_DATASET_3} ${TEST_DATASET_4} ${TEST_DATASET_5} ${TEST_DATASET_6} ${TEST_DATASET_7} ${TEST_DATASET_8} ${TEST_DATASET_9} ${TEST_DATASET_10} ${TEST_DATASET_11} ${TEST_DATASET_12} ${TEST_DATASET_13} ${TEST_DATASET_14} ${TEST_DATASET_15} ${TEST_DATASET_16} ${TEST_DATASET_17} ${TEST_DATASET_18} ${TEST_DATASET_19} ${TEST_DATASET_20} ${TEST_DATASET_21} ${TEST_DATASET_22} ${TEST_DATASET_23} ${TEST_DATASET_24} ${TEST_DATASET_25} ${TEST_DATASET_26} ${TEST_DATASET_27} ${TEST_DATASET_28} ${TEST_DATASET_29} ${TEST_DATASET_30} ${TEST_DATASET_31} ${TEST_DATASET_32} ${TEST_DATASET_33} ${TEST_DATASET_34} ${TEST_DATASET_35} ${TEST_DATASET_36} ${TEST_DATASET_37} ${TEST_DATASET_38} ${TEST_DATASET_39} ${TEST_DATASET_40} ${TEST_DATASET_41} ${TEST_DATASET_42} ${TEST_DATASET_43} ${TEST_DATASET_44} ${TEST_DATASET_45} ${TEST_DATASET_46} ${TEST_DATASET_47} ${TEST_DATASET_48} ${TEST_DATASET_49} ${TEST_DATASET_50} ${TEST_DATASET_51} ${TEST_DATASET_52} ${TEST_DATASET_53} ${TEST_DATASET_54}"

TRAIN_DATASET_PATH="\
	0.000233	${TRAIN_DATASET_0} \
	0.000282	${TRAIN_DATASET_1} \
	0.000042	${TRAIN_DATASET_2} \
	0.000805	${TRAIN_DATASET_3} \
	0.000455	${TRAIN_DATASET_4} \
	0.000844	${TRAIN_DATASET_5} \
	0.010005	${TRAIN_DATASET_6} \
	0.000182	${TRAIN_DATASET_7} \
	0.001253	${TRAIN_DATASET_8} \
	0.000421	${TRAIN_DATASET_9} \
	0.000591	${TRAIN_DATASET_10} \
	0.013306	${TRAIN_DATASET_11} \
	0.002665	${TRAIN_DATASET_12} \
	0.000435	${TRAIN_DATASET_13} \
	0.009171	${TRAIN_DATASET_14} \
	0.000440	${TRAIN_DATASET_15} \
	0.375611	${TRAIN_DATASET_16} \
	0.002410	${TRAIN_DATASET_17} \
	0.001986	${TRAIN_DATASET_18} \
	0.001105	${TRAIN_DATASET_19} \
	0.000075	${TRAIN_DATASET_20} \
	0.001119	${TRAIN_DATASET_21} \
	0.008487	${TRAIN_DATASET_22} \
	0.000264	${TRAIN_DATASET_23} \
	0.004668	${TRAIN_DATASET_24} \
	0.005131	${TRAIN_DATASET_25} \
	0.040903	${TRAIN_DATASET_26} \
	0.011350	${TRAIN_DATASET_27} \
	0.000730	${TRAIN_DATASET_28} \
	0.001366	${TRAIN_DATASET_29} \
	0.000192	${TRAIN_DATASET_30} \
	0.000034	${TRAIN_DATASET_31} \
	0.041649	${TRAIN_DATASET_32} \
	0.000029	${TRAIN_DATASET_33} \
	0.000229	${TRAIN_DATASET_34} \
	0.000034	${TRAIN_DATASET_35} \
	0.000008	${TRAIN_DATASET_36} \
	0.000064	${TRAIN_DATASET_37} \
	0.265023	${TRAIN_DATASET_38} \
	0.004635	${TRAIN_DATASET_39} \
	0.001258	${TRAIN_DATASET_40} \
	0.003781	${TRAIN_DATASET_41} \
	0.013093	${TRAIN_DATASET_42} \
	0.074965	${TRAIN_DATASET_43} \
	0.004709	${TRAIN_DATASET_44} \
	0.000278	${TRAIN_DATASET_45} \
	0.001003	${TRAIN_DATASET_46} \
	0.012508	${TRAIN_DATASET_47} \
	0.000044	${TRAIN_DATASET_48} \
	0.000095	${TRAIN_DATASET_49} \
	0.072789	${TRAIN_DATASET_50} \
	0.000170	${TRAIN_DATASET_51} \
	0.000102	${TRAIN_DATASET_52} \
	0.003507	${TRAIN_DATASET_53} \
	0.003468	${TRAIN_DATASET_54} \
    "
