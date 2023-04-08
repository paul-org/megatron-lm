TRAIN_SAMPLES=223772703
LR_DECAY_SAMPLES=190206797
RAMPUP_SAMPLES=8950908

PREFIX=/t1data/project/dataset/2022.12.15/BIN/train
TRAIN_DATASET_PATH="\
	0.000118 ${PREFIX}/ko_aihub_book_summary \
	0.000144 ${PREFIX}/ko_aihub_comm_summary \
	0.000021 ${PREFIX}/ko_aihub_conversation_emotional \
	0.000394 ${PREFIX}/ko_aihub_dialect \
	0.000222 ${PREFIX}/ko_aihub_doc_summary \
	0.000444 ${PREFIX}/ko_aihub_enko_parallel \
	0.000130 ${PREFIX}/ko_aihub_enko_social \
	0.000183 ${PREFIX}/ko_aihub_enko_tech \
	0.000402 ${PREFIX}/ko_aihub_expertise \
	0.000475 ${PREFIX}/ko_aihub_koja \
	0.004733 ${PREFIX}/ko_aihub_paper_summary \
	0.000091 ${PREFIX}/ko_aihub_reading \
	0.000641 ${PREFIX}/ko_aihub_sns \
	0.000441 ${PREFIX}/ko_aihub_translation_expertise \
	0.000207 ${PREFIX}/ko_aihub_voice_conference \
	0.000291 ${PREFIX}/ko_aihub_voice_lecture \
	0.006008 ${PREFIX}/ko_everyonecorpus_news_paper \
	0.001305 ${PREFIX}/ko_everyonecorpus_spoken \
	0.000277 ${PREFIX}/ko_everyonecorpus_web \
	0.004494 ${PREFIX}/ko_everyonecorpus_written \
	0.000211 ${PREFIX}/ko_os1_asking \
	0.297062 ${PREFIX}/ko_os1_blog \
	0.001177 ${PREFIX}/ko_os1_book \
	0.000943 ${PREFIX}/ko_os1_cafe \
	0.000543 ${PREFIX}/ko_os1_caption \
	0.000037 ${PREFIX}/ko_os1_dailydialogue \
	0.000547 ${PREFIX}/ko_os1_ebook \
	0.005166 ${PREFIX}/ko_os1_expert \
	0.000117 ${PREFIX}/ko_os1_interview \
	0.002462 ${PREFIX}/ko_os1_kin \
	0.002297 ${PREFIX}/ko_os1_magazine \
	0.022912 ${PREFIX}/ko_os1_news \
	0.005582 ${PREFIX}/ko_os1_novel \
	0.000588 ${PREFIX}/ko_os1_post \
	0.000644 ${PREFIX}/ko_os1_review \
	0.000091 ${PREFIX}/ko_os1_speech \
	0.000020 ${PREFIX}/ko_os1_term \
	0.023847 ${PREFIX}/ko_os1_thesis \
	0.000014 ${PREFIX}/ko_os2_botdialogue \
	0.000112 ${PREFIX}/ko_os2_dailydialogue \
	0.000017 ${PREFIX}/ko_os2_empatheticdialogue \
	0.000004 ${PREFIX}/ko_os2_knowledgedialogue \
	0.000031 ${PREFIX}/ko_os2_personadialogue \
	0.376007 ${PREFIX}/ko_os4_blog \
	0.124084 ${PREFIX}/ko_os4_cafe \
	0.002071 ${PREFIX}/ko_os4_news \
	0.000663 ${PREFIX}/ko_os4_thesis \
	0.001620 ${PREFIX}/ko_sec_communities \
	0.005748 ${PREFIX}/ko_skt_blog_brunch \
	0.054147 ${PREFIX}/ko_skt_blog_naver \
	0.003005 ${PREFIX}/ko_skt_conversation_emotional \
	0.000143 ${PREFIX}/ko_skt_encyclopedia \
	0.000474 ${PREFIX}/ko_skt_encyclopedia_daum \
	0.004287 ${PREFIX}/ko_skt_encyclopedia_naver_v2 \
	0.000033 ${PREFIX}/ko_skt_mms_marketing \
	0.000047 ${PREFIX}/ko_skt_news_irqa \
	0.004741 ${PREFIX}/ko_skt_news_kpf \
	0.033886 ${PREFIX}/ko_skt_news_naver \
	0.000077 ${PREFIX}/ko_skt_poem \
	0.000063 ${PREFIX}/ko_skt_report_arra \
	0.001744 ${PREFIX}/ko_skt_wiki_namu \
	0.001716 ${PREFIX}/ko_skt_wiki_wikipedia \
    "

PREFIX=/t1data/project/dataset/2022.12.15/BIN/test
PPL_DATASET_PATH="\
	${PREFIX}/ko_everyonecorpus_news_paper \
	${PREFIX}/ko_everyonecorpus_spoken \
	${PREFIX}/ko_everyonecorpus_web \
	${PREFIX}/ko_everyonecorpus_written \
	${PREFIX}/ko_os2_dailydialogue \
	${PREFIX}/ko_os2_empatheticdialogue \
	${PREFIX}/ko_os2_knowledgedialogue \
	${PREFIX}/ko_os2_personadialogue \
	${PREFIX}/ko_os1_blog \
	${PREFIX}/ko_os4_blog \
	${PREFIX}/ko_os4_news \
    "
