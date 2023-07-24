TOK_PATH=/t1data/project/tokenizers/bbpe_100k_230519

TRAIN_SAMPLES=176739657
LR_DECAY_SAMPLES=150228708
RAMPUP_SAMPLES=7069586


PREFIX=/t1data/project/dataset/2023.06.21_qf/BIN/train
TRAIN_DATASET_PATH="\
    0.000167 ${PREFIX}/ko_aihub_book_mrc \
    0.000141 ${PREFIX}/ko_aihub_book_summary \
    0.000178 ${PREFIX}/ko_aihub_comm_summary \
    0.000026 ${PREFIX}/ko_aihub_conversation_emotional \
    0.000451 ${PREFIX}/ko_aihub_dialect \
    0.000216 ${PREFIX}/ko_aihub_doc_summary \
    0.000426 ${PREFIX}/ko_aihub_enko_parallel \
    0.000124 ${PREFIX}/ko_aihub_enko_social \
    0.000188 ${PREFIX}/ko_aihub_enko_tech \
    0.000539 ${PREFIX}/ko_aihub_expertise \
    0.000576 ${PREFIX}/ko_aihub_koja \
    0.006185 ${PREFIX}/ko_aihub_paper_summary \
    0.000093 ${PREFIX}/ko_aihub_reading \
    0.000801 ${PREFIX}/ko_aihub_sns \
    0.000425 ${PREFIX}/ko_aihub_translation_expertise \
    0.000243 ${PREFIX}/ko_aihub_voice_conference \
    0.000344 ${PREFIX}/ko_aihub_voice_lecture \
    0.006371 ${PREFIX}/ko_everyonecorpus_news_paper \
    0.001679 ${PREFIX}/ko_everyonecorpus_spoken \
    0.000255 ${PREFIX}/ko_everyonecorpus_web \
    0.005282 ${PREFIX}/ko_everyonecorpus_written \
    0.000272 ${PREFIX}/ko_os1_asking \
    0.286013 ${PREFIX}/ko_os1_blog \
    0.001414 ${PREFIX}/ko_os1_book \
    0.000828 ${PREFIX}/ko_os1_cafe \
    0.000643 ${PREFIX}/ko_os1_caption \
    0.000044 ${PREFIX}/ko_os1_dailydialogue \
    0.000634 ${PREFIX}/ko_os1_ebook \
    0.008077 ${PREFIX}/ko_os1_expert \
    0.000162 ${PREFIX}/ko_os1_interview \
    0.002040 ${PREFIX}/ko_os1_kin \
    0.002314 ${PREFIX}/ko_os1_magazine \
    0.020795 ${PREFIX}/ko_os1_news \
    0.006815 ${PREFIX}/ko_os1_novel \
    0.000567 ${PREFIX}/ko_os1_post \
    0.000635 ${PREFIX}/ko_os1_review \
    0.000118 ${PREFIX}/ko_os1_speech \
    0.000024 ${PREFIX}/ko_os1_term \
    0.028959 ${PREFIX}/ko_os1_thesis \
    0.000016 ${PREFIX}/ko_os2_botdialogue \
    0.000134 ${PREFIX}/ko_os2_dailydialogue \
    0.000020 ${PREFIX}/ko_os2_empatheticdialogue \
    0.000005 ${PREFIX}/ko_os2_knowledgedialogue \
    0.000036 ${PREFIX}/ko_os2_personadialogue \
    0.380941 ${PREFIX}/ko_os4_blog \
    0.114879 ${PREFIX}/ko_os4_cafe \
    0.001992 ${PREFIX}/ko_os4_news \
    0.000819 ${PREFIX}/ko_os4_thesis \
    0.001767 ${PREFIX}/ko_sec_communities \
    0.006274 ${PREFIX}/ko_skt_blog_brunch \
    0.052952 ${PREFIX}/ko_skt_blog_naver \
    0.005433 ${PREFIX}/ko_skt_conversation_emotional \
    0.000169 ${PREFIX}/ko_skt_encyclopedia \
    0.000667 ${PREFIX}/ko_skt_encyclopedia_daum \
    0.005378 ${PREFIX}/ko_skt_encyclopedia_naver_v2 \
    0.000041 ${PREFIX}/ko_skt_news_irqa \
    0.004437 ${PREFIX}/ko_skt_news_kpf \
    0.034605 ${PREFIX}/ko_skt_news_naver \
    0.000101 ${PREFIX}/ko_skt_poem \
    0.000070 ${PREFIX}/ko_skt_report_arra \
    0.002023 ${PREFIX}/ko_skt_wiki_namu \
    0.002140 ${PREFIX}/ko_skt_wiki_wikipedia \
    "