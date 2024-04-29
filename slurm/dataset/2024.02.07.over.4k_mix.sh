TOK_PATH=/t1data/project/tokenizers/bbpe_100k_231018

## 100B
TRAIN_SAMPLES=6164930
LR_DECAY_SAMPLES=5240190
RAMPUP_SAMPLES=246590

## 10B
# TRAIN_SAMPLES=616493
# LR_DECAY_SAMPLES=524019
# RAMPUP_SAMPLES=24659

## 200B
# TRAIN_SAMPLES=12329860
# LR_DECAY_SAMPLES=10480380
# RAMPUP_SAMPLES=493180

## 300B
# TRAIN_SAMPLES=18494790
# LR_DECAY_SAMPLES=15720570
# RAMPUP_SAMPLES=739770

## 500B
# TRAIN_SAMPLES=30824650
# LR_DECAY_SAMPLES=26200950
# RAMPUP_SAMPLES=1232950

PREFIX=/t1data/project/dataset/2024.02.07/BIN/train
PREFIX_LONG=/t1data/project/dataset/2024.02.07_over_4k/BIN/train
PREFIX_en=/t1data/project/dataset/slimpajama/BIN/train
PREFIX_good=/t1data/users/kmswin7/Megatron-LM/mmap/good_train

TRAIN_DATASET_PATH="\
    0.010728 ${PREFIX_LONG}/code_starcoder \
    0.000888 ${PREFIX_LONG}/en_public_cot_collection \
    0.002796 ${PREFIX_LONG}/en_public_subtask_flan\
    0.016559 ${PREFIX_LONG}/en_public_web_culturax \
    0.013246 ${PREFIX_LONG}/en_slimpajama_book \
    0.013470 ${PREFIX_LONG}/en_slimpajama_paper_arxiv \
    0.010330 ${PREFIX_LONG}/en_slimpajama_qa_stackexchange \
    0.028914 ${PREFIX_LONG}/en_slimpajama_wiki_wikipedia \
    0.002524 ${PREFIX_LONG}/ko_aihub_book \
    0.002540 ${PREFIX_LONG}/ko_aihub_expertise \
    0.007755 ${PREFIX_LONG}/ko_aihub_paper_summary \
    0.002236 ${PREFIX_LONG}/ko_aihub_voice_conference \
    0.002336 ${PREFIX_LONG}/ko_aihub_voice_lecture \
    0.001424 ${PREFIX_LONG}/ko_dbpia_magazine \
    0.018387 ${PREFIX_LONG}/ko_everyonecorpus_spoken \
    0.011486 ${PREFIX_LONG}/ko_everyonecorpus_written \
    0.000887 ${PREFIX_LONG}/ko_konan_blog_naver \
    0.000747 ${PREFIX_LONG}/ko_lbox_law \
    0.007660 ${PREFIX_LONG}/ko_os1_blog \
    0.015454 ${PREFIX_LONG}/ko_os1_book \
    0.002232 ${PREFIX_LONG}/ko_os1_cafe \
    0.001387 ${PREFIX_LONG}/ko_os1_caption \
    0.007299 ${PREFIX_LONG}/ko_os1_expert \
    0.003624  ${PREFIX_LONG}/ko_os1_novel \
    0.002435 ${PREFIX_LONG}/ko_os1_qa_kin \
    0.010140 ${PREFIX_LONG}/ko_os4_blog \
    0.019603 ${PREFIX_LONG}/ko_os4_cafe \
    0.011067 ${PREFIX_LONG}/ko_public_web_culturax \
    0.019155 ${PREFIX_LONG}/ko_public_web_madlad400 \
    0.001485 ${PREFIX_LONG}/ko_sejong_written \
    0.000950 ${PREFIX_LONG}/ko_skt_blog_brunch \
    0.007933 ${PREFIX_LONG}/ko_skt_blog_naver \
    0.008157 ${PREFIX_LONG}/ko_skt_dialogue_adot_character \
    0.002812 ${PREFIX_LONG}/ko_skt_encyclopedia_naver_2023 \
    0.006395 ${PREFIX_LONG}/ko_skt_legals \
    0.000737 ${PREFIX_LONG}/ko_skt_news_naver \
    0.001644 ${PREFIX_LONG}/ko_skt_report_arra_attaches \
    0.029445 ${PREFIX_LONG}/ko_skt_wiki_namu \
    0.001332 ${PREFIX_LONG}/ko_skt_wiki_wikipedia \
    0.001099 ${PREFIX_LONG}/ko_sktcdt_blog_brunch \
    0.011935 ${PREFIX_LONG}/ko_sktcdt_blog_naver \
    0.011359 ${PREFIX_LONG}/ko_sktcdt_blog_post \
    0.007849 ${PREFIX_LONG}/ko_sktcdt_blog_tistory \
    0.004170 ${PREFIX_LONG}/ko_sktcdt_blog_velog \
    0.006134 ${PREFIX_LONG}/ko_sktcdt_minutes_assembly \
    0.039387 ${PREFIX_LONG}/ko_sktcdt_paper_kci \
    0.012163 ${PREFIX}/code_starcoder \
    0.004686 ${PREFIX}/en_public_cot_collection \
    0.010368 ${PREFIX}/en_public_subtask_flan \
    0.005677 ${PREFIX}/en_public_web_culturax \
    0.007947 ${PREFIX}/en_slimpajama_book \
    0.013659 ${PREFIX}/en_slimpajama_paper_arxiv \
    0.010180 ${PREFIX}/en_slimpajama_qa_stackexchange \
    0.008309 ${PREFIX_en}/en_slimpajama_c4 \
    0.008281 ${PREFIX_en}/en_slimpajama_commoncrawl \
    0.013448 ${PREFIX}/en_slimpajama_wiki_wikipedia \
    0.019886 ${PREFIX_good}/ko_aihub_book \
    0.022731 ${PREFIX_good}/ko_aihub_book_mrc \
    0.017596 ${PREFIX_good}/ko_aihub_book_summary \
    0.000827 ${PREFIX_good}/ko_aihub_comm_callcenter \
    0.000913 ${PREFIX_good}/ko_aihub_dialect \
    0.001651 ${PREFIX}/ko_aihub_doc_summary \
    0.002992 ${PREFIX_good}/ko_aihub_enko_parallel \
    0.000899 ${PREFIX}/ko_aihub_enko_social \
    0.000904 ${PREFIX_good}/ko_aihub_enko_tech \
    0.002379 ${PREFIX_good}/ko_aihub_expertise \
    0.002675 ${PREFIX_good}/ko_aihub_koja \
    0.001647 ${PREFIX_good}/ko_aihub_mrc \
    0.015065 ${PREFIX_good}/ko_aihub_news \
    0.005624 ${PREFIX_good}/ko_aihub_news_mrc \
    0.011650 ${PREFIX}/ko_aihub_paper_summary \
    0.000756 ${PREFIX_good}/ko_aihub_translation_expertise \
    0.000854 ${PREFIX_good}/ko_aihub_voice_conference \
    0.003773 ${PREFIX_good}/ko_aihub_voice_lecture \
    0.004907 ${PREFIX_good}/ko_bflysoft_news \
    0.005299 ${PREFIX_good}/ko_dbpia_magazine \
    0.011318 ${PREFIX_good}/ko_everyonecorpus_news_paper \
    0.008534 ${PREFIX_good}/ko_everyonecorpus_spoken \
    0.041891 ${PREFIX_good}/ko_everyonecorpus_written \
    0.033110 ${PREFIX_good}/ko_konan_blog_naver \
    0.003154 ${PREFIX_good}/ko_lbox_law \
    0.000827 ${PREFIX_good}/ko_os1_asking \
    0.017920 ${PREFIX_good}/ko_os1_blog \
    0.023643 ${PREFIX_good}/ko_os1_book \
    0.001031 ${PREFIX_good}/ko_os1_cafe \
    0.000701 ${PREFIX_good}/ko_os1_caption \
    0.005497 ${PREFIX_good}/ko_os1_ebook \
    0.017429 ${PREFIX_good}/ko_os1_expert \
    0.001438 ${PREFIX_good}/ko_os1_interview \
    0.002304 ${PREFIX_good}/ko_os1_magazine \
    0.002068 ${PREFIX_good}/ko_os1_news \
    0.006447 ${PREFIX_good}/ko_os1_novel \
    0.000874 ${PREFIX_good}/ko_os1_post \
    0.003740 ${PREFIX_good}/ko_os1_qa_kin \
    0.004767 ${PREFIX_good}/ko_os1_review \
    0.001049 ${PREFIX_good}/ko_os1_speech \
    0.000696 ${PREFIX_good}/ko_os1_term \
    0.010556 ${PREFIX_good}/ko_os4_blog \
    0.008878 ${PREFIX_good}/ko_os4_cafe \
    0.000972 ${PREFIX_good}/ko_os4_news \
    0.002885 ${PREFIX_good}/ko_public_subtask_nova \
    0.006615 ${PREFIX_good}/ko_public_web_culturax \
    0.004827 ${PREFIX_good}/ko_public_web_madlad400 \
    0.001180 ${PREFIX_good}/ko_sec_communities \
    0.001438 ${PREFIX_good}/ko_sejong_written \
    0.009773 ${PREFIX_good}/ko_skt_blog_brunch \
    0.003602 ${PREFIX_good}/ko_skt_blog_naver \
    0.002437 ${PREFIX_good}/ko_skt_encyclopedia \
    0.001744 ${PREFIX_good}/ko_skt_encyclopedia_daum \
    0.014255 ${PREFIX_good}/ko_skt_encyclopedia_naver_2023 \
    0.000864 ${PREFIX_good}/ko_skt_kb \
    0.003714 ${PREFIX_good}/ko_skt_legals \
    0.015749 ${PREFIX_good}/ko_skt_news_naver \
    0.002321 ${PREFIX_good}/ko_skt_report_arra_attaches \
    0.000987 ${PREFIX_good}/ko_skt_report_arra \
    0.016652 ${PREFIX_good}/ko_skt_wiki_namu \
    0.002924 ${PREFIX_good}/ko_skt_wiki_wikipedia \
    0.003491 ${PREFIX_good}/ko_sktcdt_blog_brunch \
    0.011953 ${PREFIX_good}/ko_sktcdt_blog_naver \
    0.008811 ${PREFIX_good}/ko_sktcdt_blog_post \
    0.005340 ${PREFIX_good}/ko_sktcdt_blog_tistory \
    0.006741 ${PREFIX_good}/ko_sktcdt_blog_velog \
    0.006181 ${PREFIX_good}/ko_sktcdt_minutes_assembly \
    0.046974 ${PREFIX_good}/ko_sktcdt_paper_kci \
    0.001052 ${PREFIX_good}/ko_sktcdt_web_general \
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
