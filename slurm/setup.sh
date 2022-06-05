#!/bin/bash

#############################
# train environment setting
#############################

# clone Megatron-LM repo
DIR=$HOME/Megatron-LM
if [ ! -d "$DIR" ]; then
    cd $HOME
    git clone https://github.com/SKT-LSL/Megatron-LM.git
else
    echo "$DIR exists"
fi

# import and check enroot image
cd $DIR
DOCKER_IMAGE_COUNT=`docker images | grep megatron:0.2 | wc -l`
if [[ "$DOCKER_IMAGE_COUNT" = "0" ]]; then
    docker build --network=host --tag megatron:0.2 -f docker/Dockerfile docker/
else
    echo "megatron:0.2 images exists"
fi

ENROOT_IMAGE_PATH=$DIR/enroot_image
if [ ! -f "$ENROOT_IMAGE_PATH/megatron+22.03.sqsh" ]; then
    echo "enroot import dockerd://megatron:0.2"
    mkdir -p $ENROOT_IMAGE_PATH
    enroot import --output $ENROOT_IMAGE_PATH/megatron+22.03.sqsh dockerd://megatron:0.2
else
    echo "$ENROOT_IMAGE_PATH/megatron+22.03.sqsh exists"
fi

# download slurm data
mkdir -p $DIR/dataset
if [[ "$MODE" = "check" ]] ; then
    wget -N -P $DIR/dataset https://covaistorage.blob.core.windows.net/slumtest/megatron/ko_wiki.train_text_document.idx
	wget -N -P $DIR/dataset https://covaistorage.blob.core.windows.net/slumtest/megatron/ko_wiki.train_text_document.bin
else
    for f in "daum_100" "everyone_corpus_spoken" "everyone_corpus_web" "everyone_corpus_written" "ko_petitions" "ko_wiki" "kopora_namuwiki" "naver_100" "naver_news_blog" "naver_news_culture" "naver_news_economy" "naver_news_politics" "naver_news_science" "naver_news_society" "naver_news_world"
    do
	    wget -N -P $DIR/dataset https://covaistorage.blob.core.windows.net/slumtest/BIN/$f.train_text_document.idx
	    wget -N -P $DIR/dataset https://covaistorage.blob.core.windows.net/slumtest/BIN/$f.train_text_document.bin
    done
fi

mkdir -p $DIR/logs
mkdir -p $DIR/checkpoint
mkdir -p $DIR/idx
