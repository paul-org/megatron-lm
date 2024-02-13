TOK_PATH=/t1data/project/tokenizers/bbpe_100k_231018

TRAIN_SAMPLES=24631963
LR_DECAY_SAMPLES=20937168
RAMPUP_SAMPLES=985278

PREFIX_CODE=/t1data/project/dataset/starcoderdata/BIN/train
PREFIX_EN=/t1data/project/dataset/slimpajama/BIN/train
PREFIX=/t1data/project/dataset/2023.11.25/BIN/train

PREFIX_CODE_LONG=/t1data/project/dataset/en.code.over_4k/BIN/train/starcoderdata
PREFIX_EN_LONG=/t1data/project/dataset/en.code.over_4k/BIN/train/slimpajama
PREFIX_LONG=/t1data/project/dataset/2023.11.25_over_4k/BIN/train

TRAIN_DATASET_PATH="\
    0.011574 ${PREFIX_EN}/arxiv \
    0.011104 ${PREFIX_EN}/book \
    0.035123 ${PREFIX_EN}/c4 \
    0.070006 ${PREFIX_EN}/commoncrawl \
    0.008562 ${PREFIX_EN}/stackexchange \
    0.011512 ${PREFIX_EN}/wikipedia \
    0.000002 ${PREFIX}/en_tod_doc2dial \
    0.000200 ${PREFIX}/en_tod_instructdial \
    0.000012 ${PREFIX}/en_tod_schema_guided_dialogue \
    0.000006 ${PREFIX}/en_tod_soloist_multiwoz \
    0.000007 ${PREFIX}/en_tod_taskmaster \
    0.000001 ${PREFIX}/en_tod_toolformer \
    0.000242 ${PREFIX}/ko_aihub_book \
    0.000141 ${PREFIX}/ko_aihub_book_medlaw \
    0.000062 ${PREFIX}/ko_aihub_book_mrc \
    0.000026 ${PREFIX}/ko_aihub_book_summary \
    0.000033 ${PREFIX}/ko_aihub_comm_summary \
    0.000005 ${PREFIX}/ko_aihub_conversation_emotional \
    0.000083 ${PREFIX}/ko_aihub_dialect \
    0.000045 ${PREFIX}/ko_aihub_doc_summary \
    0.000237 ${PREFIX}/ko_aihub_enko_parallel \
    0.000061 ${PREFIX}/ko_aihub_enko_social \
    0.000104 ${PREFIX}/ko_aihub_enko_tech \
    0.000105 ${PREFIX}/ko_aihub_expertise \
    0.000098 ${PREFIX}/ko_aihub_koja \
    0.000023 ${PREFIX}/ko_aihub_news_mrc \
    0.001240 ${PREFIX}/ko_aihub_paper_summary \
    0.000014 ${PREFIX}/ko_aihub_reading \
    0.000148 ${PREFIX}/ko_aihub_sns \
    0.000118 ${PREFIX}/ko_aihub_translation_expertise \
    0.000045 ${PREFIX}/ko_aihub_voice_conference \
    0.000064 ${PREFIX}/ko_aihub_voice_lecture \
    0.001038 ${PREFIX}/ko_everyonecorpus_news_paper \
    0.000299 ${PREFIX}/ko_everyonecorpus_spoken \
    0.000002 ${PREFIX}/ko_everyonecorpus_web \
    0.000887 ${PREFIX}/ko_everyonecorpus_written \
    0.087365 ${PREFIX}/ko_konan_blog_naver \
    0.000025 ${PREFIX}/ko_os1_asking \
    0.040390 ${PREFIX}/ko_os1_blog \
    0.000264 ${PREFIX}/ko_os1_book \
    0.000052 ${PREFIX}/ko_os1_cafe \
    0.000119 ${PREFIX}/ko_os1_caption \
    0.000008 ${PREFIX}/ko_os1_dailydialogue \
    0.000117 ${PREFIX}/ko_os1_ebook \
    0.001400 ${PREFIX}/ko_os1_expert \
    0.000029 ${PREFIX}/ko_os1_interview \
    0.000259 ${PREFIX}/ko_os1_kin \
    0.000344 ${PREFIX}/ko_os1_magazine \
    0.003470 ${PREFIX}/ko_os1_news \
    0.001218 ${PREFIX}/ko_os1_novel \
    0.000054 ${PREFIX}/ko_os1_post \
    0.000096 ${PREFIX}/ko_os1_review \
    0.000021 ${PREFIX}/ko_os1_speech \
    0.000002 ${PREFIX}/ko_os1_term \
    0.000003 ${PREFIX}/ko_os2_botdialogue \
    0.000025 ${PREFIX}/ko_os2_dailydialogue \
    0.000004 ${PREFIX}/ko_os2_empatheticdialogue \
    0.000001 ${PREFIX}/ko_os2_knowledgedialogue \
    0.000007 ${PREFIX}/ko_os2_personadialogue \
    0.056856 ${PREFIX}/ko_os4_blog \
    0.008964 ${PREFIX}/ko_os4_cafe \
    0.000303 ${PREFIX}/ko_os4_news \
    0.000039 ${PREFIX}/ko_public_parallel \
    0.000586 ${PREFIX}/ko_public_subtask_nova \
    0.005419 ${PREFIX}/ko_public_web_culturax \
    0.000119 ${PREFIX}/ko_sec_communities \
    0.000084 ${PREFIX}/ko_sejong_written \
    0.000557 ${PREFIX}/ko_skt_blog_brunch \
    0.008838 ${PREFIX}/ko_skt_blog_naver \
    0.001007 ${PREFIX}/ko_skt_conversation_emotional \
    0.000010 ${PREFIX}/ko_skt_encyclopedia \
    0.000112 ${PREFIX}/ko_skt_encyclopedia_daum \
    0.001171 ${PREFIX}/ko_skt_encyclopedia_naver_2023 \
    0.000084 ${PREFIX}/ko_skt_kb_btv \
    0.000007 ${PREFIX}/ko_skt_news_irqa \
    0.006213 ${PREFIX}/ko_skt_news_naver \
    0.000009 ${PREFIX}/ko_skt_poem \
    0.000013 ${PREFIX}/ko_skt_report_arra \
    0.000304 ${PREFIX}/ko_skt_wiki_namu \
    0.000207 ${PREFIX}/ko_skt_wiki_wikipedia \
    0.000772 ${PREFIX}/ko_sktcdt_blog_brunch \
    0.026301 ${PREFIX}/ko_sktcdt_blog_naver \
    0.002681 ${PREFIX}/ko_sktcdt_blog_post \
    0.008184 ${PREFIX}/ko_sktcdt_blog_tistory \
    0.000772 ${PREFIX}/ko_sktcdt_blog_velog \
    0.000320 ${PREFIX}/ko_sktcdt_minutes_assembly \
    0.001336 ${PREFIX}/ko_sktcdt_news_kpf \
    0.003690 ${PREFIX}/ko_sktcdt_paper_kci \
    0.000121 ${PREFIX}/ko_sktcdt_web_general \
    0.000043 ${PREFIX}/ko_sktcdt_web_telco \
    0.000152 ${PREFIX_CODE}/assembly \
    0.004317 ${PREFIX_CODE}/c \
    0.000112 ${PREFIX_CODE}/common-lisp \
    0.003544 ${PREFIX_CODE}/cpp \
    0.002443 ${PREFIX_CODE}/c-sharp \
    0.001009 ${PREFIX_CODE}/css \
    0.000220 ${PREFIX_CODE}/dart \
    0.000142 ${PREFIX_CODE}/fortran \
    0.003652 ${PREFIX_CODE}/git-commits-cleaned \
    0.003768 ${PREFIX_CODE}/github-issues-filtered-structured \
    0.001857 ${PREFIX_CODE}/go \
    0.000053 ${PREFIX_CODE}/groovy \
    0.000145 ${PREFIX_CODE}/haskell \
    0.002099 ${PREFIX_CODE}/html \
    0.005238 ${PREFIX_CODE}/java \
    0.004244 ${PREFIX_CODE}/javascript \
    0.000066 ${PREFIX_CODE}/java-server-pages \
    0.000446 ${PREFIX_CODE}/json \
    0.000102 ${PREFIX_CODE}/julia \
    0.000524 ${PREFIX_CODE}/jupyter-scripts-dedup-filtered \
    0.000448 ${PREFIX_CODE}/jupyter-structured-clean-dedup \
    0.000334 ${PREFIX_CODE}/kotlin \
    0.000219 ${PREFIX_CODE}/lua \
    0.000109 ${PREFIX_CODE}/makefile \
    0.005473 ${PREFIX_CODE}/markdown \
    0.000103 ${PREFIX_CODE}/mathematica \
    0.000073 ${PREFIX_CODE}/ocaml \
    0.000126 ${PREFIX_CODE}/pascal \
    0.000171 ${PREFIX_CODE}/perl \
    0.003837 ${PREFIX_CODE}/php \
    0.000065 ${PREFIX_CODE}/powershell \
    0.003956 ${PREFIX_CODE}/python \
    0.000219 ${PREFIX_CODE}/restructuredtext \
    0.000455 ${PREFIX_CODE}/ruby \
    0.000607 ${PREFIX_CODE}/rust \
    0.000298 ${PREFIX_CODE}/scala \
    0.000238 ${PREFIX_CODE}/shell \
    0.000059 ${PREFIX_CODE}/solidity \
    0.000997 ${PREFIX_CODE}/sql \
    0.000377 ${PREFIX_CODE}/tex \
    0.001677 ${PREFIX_CODE}/typescript \
    0.000082 ${PREFIX_CODE}/vhdl \
    0.000085 ${PREFIX_CODE}/visual-basic \
    0.000274 ${PREFIX_CODE}/yaml \
    0.066366 ${PREFIX_EN_LONG}/arxiv \
    0.065300 ${PREFIX_EN_LONG}/book \
    0.009844 ${PREFIX_EN_LONG}/c4 \
    0.076258 ${PREFIX_EN_LONG}/commoncrawl \
    0.001781 ${PREFIX_EN_LONG}/stackexchange \
    0.011901 ${PREFIX_EN_LONG}/wikipedia \
    0.003548 ${PREFIX_LONG}/ko_aihub_book \
    0.000056 ${PREFIX_LONG}/ko_aihub_book_medlaw \
    0.000252 ${PREFIX_LONG}/ko_aihub_expertise \
    0.007791 ${PREFIX_LONG}/ko_aihub_paper_summary \
    0.000262 ${PREFIX_LONG}/ko_aihub_voice_conference \
    0.000305 ${PREFIX_LONG}/ko_aihub_voice_lecture \
    0.001769 ${PREFIX_LONG}/ko_everyonecorpus_spoken \
    0.010378 ${PREFIX_LONG}/ko_everyonecorpus_written \
    0.001074 ${PREFIX_LONG}/ko_konan_blog_naver \
    0.009512 ${PREFIX_LONG}/ko_os1_blog \
    0.001553 ${PREFIX_LONG}/ko_os1_book \
    0.000217 ${PREFIX_LONG}/ko_os1_cafe \
    0.000584 ${PREFIX_LONG}/ko_os1_ebook \
    0.006821 ${PREFIX_LONG}/ko_os1_expert \
    0.000359 ${PREFIX_LONG}/ko_os1_novel \
    0.010234 ${PREFIX_LONG}/ko_os4_blog \
    0.014675 ${PREFIX_LONG}/ko_os4_cafe \
    0.018503 ${PREFIX_LONG}/ko_public_web_culturax \
    0.000163 ${PREFIX_LONG}/ko_sejong_written \
    0.000087 ${PREFIX_LONG}/ko_skt_blog_brunch \
    0.010738 ${PREFIX_LONG}/ko_skt_blog_naver \
    0.000246 ${PREFIX_LONG}/ko_skt_encyclopedia_naver_2023 \
    0.000614 ${PREFIX_LONG}/ko_skt_wiki_namu \
    0.000099 ${PREFIX_LONG}/ko_skt_wiki_wikipedia \
    0.000143 ${PREFIX_LONG}/ko_sktcdt_blog_brunch \
    0.012459 ${PREFIX_LONG}/ko_sktcdt_blog_naver \
    0.001196 ${PREFIX_LONG}/ko_sktcdt_blog_post \
    0.007767 ${PREFIX_LONG}/ko_sktcdt_blog_tistory \
    0.000639 ${PREFIX_LONG}/ko_sktcdt_blog_velog \
    0.007348 ${PREFIX_LONG}/ko_sktcdt_minutes_assembly \
    0.034789 ${PREFIX_LONG}/ko_sktcdt_paper_kci \
    0.000595 ${PREFIX_CODE_LONG}/assembly \
    0.015334 ${PREFIX_CODE_LONG}/c \
    0.000527 ${PREFIX_CODE_LONG}/common-lisp \
    0.011713 ${PREFIX_CODE_LONG}/cpp \
    0.005470 ${PREFIX_CODE_LONG}/c-sharp \
    0.003120 ${PREFIX_CODE_LONG}/css \
    0.000432 ${PREFIX_CODE_LONG}/dart \
    0.000588 ${PREFIX_CODE_LONG}/fortran \
    0.006671 ${PREFIX_CODE_LONG}/git-commits-cleaned \
    0.002181 ${PREFIX_CODE_LONG}/github-issues-filtered-structured \
    0.004991 ${PREFIX_CODE_LONG}/go \
    0.000075 ${PREFIX_CODE_LONG}/groovy \
    0.000270 ${PREFIX_CODE_LONG}/haskell \
    0.007863 ${PREFIX_CODE_LONG}/html \
    0.010371 ${PREFIX_CODE_LONG}/java \
    0.009027 ${PREFIX_CODE_LONG}/javascript \
    0.000100 ${PREFIX_CODE_LONG}/java-server-pages \
    0.000004 ${PREFIX_CODE_LONG}/json \
    0.000198 ${PREFIX_CODE_LONG}/julia \
    0.001056 ${PREFIX_CODE_LONG}/jupyter-scripts-dedup-filtered \
    0.001088 ${PREFIX_CODE_LONG}/jupyter-structured-clean-dedup \
    0.000290 ${PREFIX_CODE_LONG}/kotlin \
    0.000644 ${PREFIX_CODE_LONG}/lua \
    0.012675 ${PREFIX_CODE_LONG}/makefile \
    0.024270 ${PREFIX_CODE_LONG}/markdown \
    0.000522 ${PREFIX_CODE_LONG}/mathematica \
    0.000240 ${PREFIX_CODE_LONG}/ocaml \
    0.000578 ${PREFIX_CODE_LONG}/pascal \
    0.000530 ${PREFIX_CODE_LONG}/perl \
    0.007015 ${PREFIX_CODE_LONG}/php \
    0.000139 ${PREFIX_CODE_LONG}/powershell \
    0.008314 ${PREFIX_CODE_LONG}/python \
    0.000557 ${PREFIX_CODE_LONG}/restructuredtext \
    0.000562 ${PREFIX_CODE_LONG}/ruby \
    0.001720 ${PREFIX_CODE_LONG}/rust \
    0.000413 ${PREFIX_CODE_LONG}/scala \
    0.000236 ${PREFIX_CODE_LONG}/shell \
    0.000186 ${PREFIX_CODE_LONG}/solidity \
    0.005032 ${PREFIX_CODE_LONG}/sql \
    0.001563 ${PREFIX_CODE_LONG}/tex \
    0.002500 ${PREFIX_CODE_LONG}/typescript \
    0.000391 ${PREFIX_CODE_LONG}/vhdl \
    0.000294 ${PREFIX_CODE_LONG}/visual-basic \
    "

PREFIX=/t1data/project/dataset/2022.12.15/BIN/test
# PREFIX=/sas_data/project/dataset/to_sas/to_sas/2022.12.15/BIN/test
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
