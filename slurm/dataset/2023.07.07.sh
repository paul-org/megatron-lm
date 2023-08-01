TOK_PATH=/t1data/project/tokenizers/bbpe

TRAIN_SAMPLES=498476930
LR_DECAY_SAMPLES=423705390
RAMPUP_SAMPLES=19939077

PREFIX_CODE=/t1data/project/dataset/starcoderdata/BIN/train
PREFIX_EN=/t1data/project/dataset/slimpajama/BIN/train
PREFIX=/t1data/project/dataset/2023.07.07/BIN/train
TRAIN_DATASET_PATH="\
    0.026915 ${PREFIX_EN}/arxiv \
    0.025820 ${PREFIX_EN}/book \
    0.081674 ${PREFIX_EN}/c4 \
    0.162792 ${PREFIX_EN}/commoncrawl \
    0.019910 ${PREFIX_EN}/stackexchange \
    0.026771 ${PREFIX_EN}/wikipedia \
    0.000072 ${PREFIX}/ko_aihub_book_mrc \
    0.000060 ${PREFIX}/ko_aihub_book_summary \
    0.000076 ${PREFIX}/ko_aihub_comm_summary \
    0.000011 ${PREFIX}/ko_aihub_conversation_emotional \
    0.000194 ${PREFIX}/ko_aihub_dialect \
    0.000071 ${PREFIX}/ko_aihub_doc_summary \
    0.000183 ${PREFIX}/ko_aihub_enko_parallel \
    0.000053 ${PREFIX}/ko_aihub_enko_social \
    0.000081 ${PREFIX}/ko_aihub_enko_tech \
    0.000234 ${PREFIX}/ko_aihub_expertise \
    0.000248 ${PREFIX}/ko_aihub_koja \
    0.002659 ${PREFIX}/ko_aihub_paper_summary \
    0.000033 ${PREFIX}/ko_aihub_reading \
    0.000344 ${PREFIX}/ko_aihub_sns \
    0.000183 ${PREFIX}/ko_aihub_translation_expertise \
    0.000104 ${PREFIX}/ko_aihub_voice_conference \
    0.000148 ${PREFIX}/ko_aihub_voice_lecture \
    0.002651 ${PREFIX}/ko_everyonecorpus_news_paper \
    0.000722 ${PREFIX}/ko_everyonecorpus_spoken \
    0.000031 ${PREFIX}/ko_everyonecorpus_web \
    0.002270 ${PREFIX}/ko_everyonecorpus_written \
    0.052484 ${PREFIX}/ko_konan_blog_naver_001 \
    0.052497 ${PREFIX}/ko_konan_blog_naver_002 \
    0.052529 ${PREFIX}/ko_konan_blog_naver_003 \
    0.052578 ${PREFIX}/ko_konan_blog_naver_004 \
    0.007914 ${PREFIX}/ko_konan_blog_naver_005 \
    0.000010 ${PREFIX}/ko_korpora_korean_parallel \
    0.000058 ${PREFIX}/ko_os1_asking \
    0.101967 ${PREFIX}/ko_os1_blog \
    0.000611 ${PREFIX}/ko_os1_book \
    0.000127 ${PREFIX}/ko_os1_cafe \
    0.000276 ${PREFIX}/ko_os1_caption \
    0.000019 ${PREFIX}/ko_os1_dailydialogue \
    0.000273 ${PREFIX}/ko_os1_ebook \
    0.003472 ${PREFIX}/ko_os1_expert \
    0.000070 ${PREFIX}/ko_os1_interview \
    0.000588 ${PREFIX}/ko_os1_kin \
    0.000953 ${PREFIX}/ko_os1_magazine \
    0.008819 ${PREFIX}/ko_os1_news \
    0.002930 ${PREFIX}/ko_os1_novel \
    0.000206 ${PREFIX}/ko_os1_post \
    0.000247 ${PREFIX}/ko_os1_review \
    0.000051 ${PREFIX}/ko_os1_speech \
    0.000010 ${PREFIX}/ko_os1_term \
    0.000007 ${PREFIX}/ko_os2_botdialogue \
    0.000058 ${PREFIX}/ko_os2_dailydialogue \
    0.000009 ${PREFIX}/ko_os2_empatheticdialogue \
    0.000002 ${PREFIX}/ko_os2_knowledgedialogue \
    0.000015 ${PREFIX}/ko_os2_personadialogue \
    0.139241 ${PREFIX}/ko_os4_blog \
    0.021292 ${PREFIX}/ko_os4_cafe \
    0.000824 ${PREFIX}/ko_os4_news \
    0.000004 ${PREFIX}/ko_public_bible_uedin \
    0.000015 ${PREFIX}/ko_public_multitarget_ted_talks \
    0.000149 ${PREFIX}/ko_sec_communities \
    0.001694 ${PREFIX}/ko_skt_blog_brunch \
    0.018290 ${PREFIX}/ko_skt_blog_naver \
    0.002337 ${PREFIX}/ko_skt_conversation_emotional \
    0.000073 ${PREFIX}/ko_skt_encyclopedia \
    0.000308 ${PREFIX}/ko_skt_encyclopedia_daum \
    0.002167 ${PREFIX}/ko_skt_encyclopedia_naver_2023 \
    0.000024 ${PREFIX}/ko_skt_news_irqa \
    0.001858 ${PREFIX}/ko_skt_news_kpf \
    0.014614 ${PREFIX}/ko_skt_news_naver \
    0.000044 ${PREFIX}/ko_skt_poem \
    0.000030 ${PREFIX}/ko_skt_report_arra \
    0.000839 ${PREFIX}/ko_skt_wiki_namu \
    0.000482 ${PREFIX}/ko_skt_wiki_wikipedia \
    0.000030 ${PREFIX_CODE}/ada \
    0.000013 ${PREFIX_CODE}/agda \
    0.000001 ${PREFIX_CODE}/alloy \
    0.000007 ${PREFIX_CODE}/antlr \
    0.000001 ${PREFIX_CODE}/applescript \
    0.000283 ${PREFIX_CODE}/assembly \
    0.000003 ${PREFIX_CODE}/awk \
    0.000035 ${PREFIX_CODE}/batchfile \
    0.000004 ${PREFIX_CODE}/bluespec \
    0.008032 ${PREFIX_CODE}/c-sharp \
    0.000056 ${PREFIX_CODE}/c \
    0.000064 ${PREFIX_CODE}/clojure \
    0.000079 ${PREFIX_CODE}/cmake \
    0.000208 ${PREFIX_CODE}/coffeescript \
    0.006594 ${PREFIX_CODE}/common-lisp \
    0.004545 ${PREFIX_CODE}/cpp \
    0.001877 ${PREFIX_CODE}/css \
    0.000078 ${PREFIX_CODE}/cuda \
    0.000409 ${PREFIX_CODE}/dart \
    0.000060 ${PREFIX_CODE}/dockerfile \
    0.000093 ${PREFIX_CODE}/elixir \
    0.000032 ${PREFIX_CODE}/elm \
    0.000053 ${PREFIX_CODE}/emacs-lisp \
    0.000093 ${PREFIX_CODE}/erlang \
    0.000265 ${PREFIX_CODE}/f-sharp \
    0.000068 ${PREFIX_CODE}/fortran \
    0.006795 ${PREFIX_CODE}/git-commits-cleaned \
    0.007009 ${PREFIX_CODE}/github-issues-filtered-structured \
    0.000065 ${PREFIX_CODE}/glsl \
    0.003454 ${PREFIX_CODE}/go \
    0.000098 ${PREFIX_CODE}/groovy \
    0.000270 ${PREFIX_CODE}/haskell \
    0.003904 ${PREFIX_CODE}/html \
    0.000004 ${PREFIX_CODE}/idris \
    0.000013 ${PREFIX_CODE}/isabelle \
    0.009745 ${PREFIX_CODE}/java-server-pages \
    0.007896 ${PREFIX_CODE}/java \
    0.000123 ${PREFIX_CODE}/javascript \
    0.000829 ${PREFIX_CODE}/json \
    0.000190 ${PREFIX_CODE}/julia \
    0.000975 ${PREFIX_CODE}/jupyter-scripts-dedup-filtered \
    0.000834 ${PREFIX_CODE}/jupyter-structured-clean-dedup \
    0.000622 ${PREFIX_CODE}/kotlin \
    0.000015 ${PREFIX_CODE}/lean \
    0.000001 ${PREFIX_CODE}/literate-agda \
    0.000001 ${PREFIX_CODE}/literate-coffeescript \
    0.000007 ${PREFIX_CODE}/literate-haskell \
    0.000408 ${PREFIX_CODE}/lua \
    0.000203 ${PREFIX_CODE}/makefile \
    0.000001 ${PREFIX_CODE}/maple \
    0.010181 ${PREFIX_CODE}/markdown \
    0.000192 ${PREFIX_CODE}/mathematica \
    0.000135 ${PREFIX_CODE}/ocaml \
    0.000234 ${PREFIX_CODE}/pascal \
    0.000317 ${PREFIX_CODE}/perl \
    0.007138 ${PREFIX_CODE}/php \
    0.000122 ${PREFIX_CODE}/powershell \
    0.000001 ${PREFIX_CODE}/prolog \
    0.000039 ${PREFIX_CODE}/protocol-buffer \
    0.007359 ${PREFIX_CODE}/python \
    0.000003 ${PREFIX_CODE}/r \
    0.000039 ${PREFIX_CODE}/racket \
    0.000407 ${PREFIX_CODE}/restructuredtext \
    0.000008 ${PREFIX_CODE}/rmarkdown \
    0.000846 ${PREFIX_CODE}/ruby \
    0.001129 ${PREFIX_CODE}/rust \
    0.000019 ${PREFIX_CODE}/sas \
    0.000555 ${PREFIX_CODE}/scala \
    0.000027 ${PREFIX_CODE}/scheme \
    0.000442 ${PREFIX_CODE}/shell \
    0.000078 ${PREFIX_CODE}/smalltalk \
    0.000109 ${PREFIX_CODE}/solidity \
    0.000006 ${PREFIX_CODE}/sparql \
    0.001854 ${PREFIX_CODE}/sql \
    0.000002 ${PREFIX_CODE}/stan \
    0.000027 ${PREFIX_CODE}/standard-ml \
    0.000062 ${PREFIX_CODE}/stata \
    0.000061 ${PREFIX_CODE}/systemverilog \
    0.000048 ${PREFIX_CODE}/tcl \
    0.000003 ${PREFIX_CODE}/tcsh \
    0.000702 ${PREFIX_CODE}/tex \
    0.000002 ${PREFIX_CODE}/thrift \
    0.003119 ${PREFIX_CODE}/typescript \
    0.000153 ${PREFIX_CODE}/vhdl \
    0.000158 ${PREFIX_CODE}/visual-basic \
    0.000058 ${PREFIX_CODE}/xslt \
    0.000015 ${PREFIX_CODE}/yacc \
    0.000507 ${PREFIX_CODE}/yaml \
    0.000023 ${PREFIX_CODE}/zig \
    "

PREFIX=/t1data/project/dataset/2022.12.15/BIN/test_bbpe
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
