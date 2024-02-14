TOK_PATH=/t1data/project/tokenizers/bbpe_100k_231018

TRAIN_SAMPLES=374517692
LR_DECAY_SAMPLES=318340038
RAMPUP_SAMPLES=14980707

PREFIX=/t1data/project/dataset/2024.02.07/BIN/train
PREFIX_en=/t1data/project/dataset/slimpajama/BIN/train
PREFIX_etc=/t1data/project/dataset/culturax/BIN
TRAIN_DATASET_PATH="\
    0.111391 ${PREFIX}/code_starcoder \
    0.000002 ${PREFIX}/de_dt_cas \
    0.010028 ${PREFIX_etc}/de_public_web_culturax \
    0.000307 ${PREFIX}/en_public_cot_collection \
    0.067823 ${PREFIX}/en_public_subtask_flan\
    0.034659 ${PREFIX}/en_slimpajama_book \
    0.017871 ${PREFIX}/en_slimpajama_paper_arxiv \
    0.013318 ${PREFIX}/en_slimpajama_qa_stackexchange \
    0.097836 ${PREFIX_en}/en_slimpajama_c4 \
    0.151672 ${PREFIX_en}/en_slimpajama_commoncrawl \
    0.017595 ${PREFIX}/en_slimpajama_wiki_wikipedia \
    0.000003 ${PREFIX}/en_tod_doc2dial \
    0.000314 ${PREFIX}/en_tod_instructdial \
    0.000018 ${PREFIX}/en_tod_schema_guided_dialogue \
    0.000010 ${PREFIX}/en_tod_soloist_multiwoz \
    0.000010 ${PREFIX}/en_tod_taskmaster \
    0.000001 ${PREFIX}/en_tod_toolformer \
    0.010124 ${PREFIX_etc}/es_public_web_culturax \
    0.010185 ${PREFIX_etc}/fr_public_web_culturax \
    0.010228 ${PREFIX_etc}/ja_public_web_culturax \
    0.000396 ${PREFIX}/ko_aihub_book \
    0.000216 ${PREFIX}/ko_aihub_book_medlaw \
    0.000094 ${PREFIX}/ko_aihub_book_mrc \
    0.000036 ${PREFIX}/ko_aihub_book_summary \
    0.000039 ${PREFIX}/ko_aihub_comm_callcenter \
    0.000007 ${PREFIX}/ko_aihub_comm_emotional \
    0.000034 ${PREFIX}/ko_aihub_comm_summary \
    0.000023 ${PREFIX}/ko_aihub_dailydialogue \
    0.000085 ${PREFIX}/ko_aihub_dialect \
    0.000082 ${PREFIX}/ko_aihub_doc_summary \
    0.000137 ${PREFIX}/ko_aihub_enko_parallel \
    0.000039 ${PREFIX}/ko_aihub_enko_social \
    0.000060 ${PREFIX}/ko_aihub_enko_tech \
    0.000095 ${PREFIX}/ko_aihub_euro_broadcast_parallel \
    0.000123 ${PREFIX}/ko_aihub_euro_parallel \
    0.000156 ${PREFIX}/ko_aihub_expertise \
    0.000209 ${PREFIX}/ko_aihub_koja \
    0.000026 ${PREFIX}/ko_aihub_mrc \
    0.001340 ${PREFIX}/ko_aihub_news \
    0.000041 ${PREFIX}/ko_aihub_news_mrc \
    0.001704 ${PREFIX}/ko_aihub_paper_summary \
    0.000050 ${PREFIX}/ko_aihub_sns_2023 \
    0.000209 ${PREFIX}/ko_aihub_sns \
    0.000120 ${PREFIX}/ko_aihub_translation_expertise \
    0.000041 ${PREFIX}/ko_aihub_voice_conference \
    0.000023 ${PREFIX}/ko_aihub_voice_counsel \
    0.000056 ${PREFIX}/ko_aihub_voice_lecture \
    0.000712 ${PREFIX}/ko_bflysoft_news \
    0.000085 ${PREFIX}/ko_dbpia_magazine \
    0.001718 ${PREFIX}/ko_everyonecorpus_news_paper \
    0.000319 ${PREFIX}/ko_everyonecorpus_spoken \
    0.000020 ${PREFIX}/ko_everyonecorpus_web \
    0.001510 ${PREFIX}/ko_everyonecorpus_written \
    0.140521 ${PREFIX}/ko_konan_blog_naver \
    0.000416 ${PREFIX}/ko_lbox_law \
    0.000078 ${PREFIX}/ko_os1_asking \
    0.064519 ${PREFIX}/ko_os1_blog \
    0.000405 ${PREFIX}/ko_os1_book \
    0.000086 ${PREFIX}/ko_os1_cafe \
    0.000184 ${PREFIX}/ko_os1_caption \
    0.000008 ${PREFIX}/ko_os1_dailydialogue \
    0.000181 ${PREFIX}/ko_os1_ebook \
    0.002283 ${PREFIX}/ko_os1_expert \
    0.000031 ${PREFIX}/ko_os1_interview \
    0.000458 ${PREFIX}/ko_os1_magazine \
    0.005538 ${PREFIX}/ko_os1_news \
    0.003877 ${PREFIX}/ko_os1_novel \
    0.000115 ${PREFIX}/ko_os1_post \
    0.000622 ${PREFIX}/ko_os1_qa_kin \
    0.000155 ${PREFIX}/ko_os1_review \
    0.000034 ${PREFIX}/ko_os1_speech \
    0.000005 ${PREFIX}/ko_os1_term \
    0.000005 ${PREFIX}/ko_os2_botdialogue \
    0.000038 ${PREFIX}/ko_os2_dailydialogue \
    0.000006 ${PREFIX}/ko_os2_empatheticdialogue \
    0.000001 ${PREFIX}/ko_os2_knowledgedialogue \
    0.000010 ${PREFIX}/ko_os2_personadialogue \
    0.091317 ${PREFIX}/ko_os4_blog \
    0.014038 ${PREFIX}/ko_os4_cafe \
    0.000551 ${PREFIX}/ko_os4_news \
    0.000019 ${PREFIX}/ko_public_parallel \
    0.000803 ${PREFIX}/ko_public_subtask_nova \
    0.006641 ${PREFIX}/ko_public_web_culturax \
    0.006145 ${PREFIX}/ko_public_web_madlad400 \
    0.000102 ${PREFIX}/ko_sec_communities \
    0.000136 ${PREFIX}/ko_sejong_written \
    0.000756 ${PREFIX}/ko_skt_blog_brunch \
    0.011874 ${PREFIX}/ko_skt_blog_naver \
    0.000914 ${PREFIX}/ko_skt_cas_refine \
    0.000071 ${PREFIX}/ko_skt_cas_sft \
    0.000838 ${PREFIX}/ko_skt_comm_emotional \
    0.000283 ${PREFIX}/ko_skt_dialogue_adot_character \
    0.000016 ${PREFIX}/ko_skt_encyclopedia \
    0.000173 ${PREFIX}/ko_skt_encyclopedia_daum \
    0.001471 ${PREFIX}/ko_skt_encyclopedia_naver_2023 \
    0.002612 ${PREFIX}/ko_skt_kb \
    0.000487 ${PREFIX}/ko_skt_legals \
    0.000010 ${PREFIX}/ko_skt_mkis_attaches \
    0.000029 ${PREFIX}/ko_skt_mkis \
    0.000014 ${PREFIX}/ko_skt_news_irqa \
    0.008962 ${PREFIX}/ko_skt_news_naver \
    0.000014 ${PREFIX}/ko_skt_poem \
    0.000498 ${PREFIX}/ko_skt_report_arra_attaches \
    0.000130 ${PREFIX}/ko_skt_report_arra \
    0.000563 ${PREFIX}/ko_skt_wiki_namu \
    0.000314 ${PREFIX}/ko_skt_wiki_wikipedia \
    0.001235 ${PREFIX}/ko_sktcdt_blog_brunch \
    0.041093 ${PREFIX}/ko_sktcdt_blog_naver \
    0.004160 ${PREFIX}/ko_sktcdt_blog_post \
    0.012965 ${PREFIX}/ko_sktcdt_blog_tistory \
    0.001084 ${PREFIX}/ko_sktcdt_blog_velog \
    0.000411 ${PREFIX}/ko_sktcdt_minutes_assembly \
    0.006431 ${PREFIX}/ko_sktcdt_paper_kci \
    0.000056 ${PREFIX}/ko_sktcdt_web_general \
    0.000008 ${PREFIX}/ko_sktcdt_web_telco \
    "

PREFIX=/t1data/project/dataset/2022.12.15/BIN/test
PPL_DATASET_PATH="\
    ${PREFIX}/ko_aihub_book_mrc \
    ${PREFIX}/ko_aihub_book_summary \
    ${PREFIX}/ko_aihub_conversation_emotional \
    ${PREFIX}/ko_aihub_enko_parallel \
    ${PREFIX}/ko_everyonecorpus_spoken \
    ${PREFIX}/ko_os1_speech \
    ${PREFIX}/ko_os4_blog \
    ${PREFIX}/ko_skt_encyclopedia_naver_v2 \
    ${PREFIX}/ko_skt_news_naver \
    ${PREFIX}/ko_skt_poem \
    "



















































































































