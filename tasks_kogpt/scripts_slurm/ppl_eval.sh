#!/bin/bash
# Please run this script at the project root

CORPUS=("ai_hub_en_ko_parallel"
    "brunch"
    "daum_100"
    "everyone_corpus_newspaper"
    "everyone_corpus_spoken"
    "everyone_corpus_web"
    "everyone_corpus_written"
    "ko_poem"
    "ko_wiki"
    "kpfnews"
    "marketing_mms"
    "money_today"
    "namu_wiki"
    "naver_100_v2"
    "naver_blog"
    "naver_news"
    "nugu_emotional_chitchatdb"
    "nugu_encyclopedia"
    "os1_ko_blog"
    "os1_ko_cafe"
    "os1_ko_council"
    "os1_ko_dic"
    "os1_ko_ebook"
    "os1_ko_expert"
    "os1_ko_kin"
    "os1_ko_magazine"
    "os1_ko_notice"
    "os1_ko_novel"
    "os1_ko_patent"
    "os1_ko_post"
    "os1_ko_rule"
    "os1_ko_speech"
    "os1_ko_term"
    "os1_ko_thesis")

DIR=$(pwd)
for CORPUS in ${CORPUS[@]}; do
        sbatch $DIR/slurm/oci.18B.nodes.1.gpu.4.ppl_evaluation.sh $CORPUS
done
