#!/bin/sh

#############################
# train environment setting
#############################

#git clone Megatron-LM repo & tokenizer
DIR=$HOME/Megatron-LM
if [ ! -d "$DIR" ]; then
    cd $HOME
    git clone https://github.com/SKT-LSL/Megatron-LM.git
else
    echo "$DIR exists"
fi

#enroot import and image check
cd $DIR
DOCKER_IMAGE_COUNT=`docker images | grep megatron:0.2 | wc -l`
if [[ "$DOCKER_IMAGE_COUNT" = "0"]]
    docker build --tag megatron:0.2 -f docker/Dockerfile .  #FIXME: can't build an image
else
    echo "megatron:0.2 images exists"
fi

ENROOT_IMAGE_PATH=$DIR/enroot_image
if [ ! -f "$ENROOT_IMAGE_PATH/megatron+0.2.sqsh" ]; then
    echo "enroot import dockerd://megatron:0.2"
    mkdir -p $ENROOT_IMAGE_PATH
    enroot import dockerd://megatron:0.2    #FIXME need 'docker login'
    mv megatron+0.2.sqsh $ENROOT_IMAGE_PATH
else
    echo "$ENROOT_IMAGE_PATH/megatron+0.2.sqsh exists"
fi

#slum data download
mkdir -p $DIR/dataset
if [[ "$MODE" = "check" ]] ; then
	wget -O $DIR/dataset/ko_wiki.train_text_document.bin https://covaistorage.blob.core.windows.net/slumtest/megatron/ko_wiki.train_text_document.bin
    wget -O $DIR/dataset/ko_wiki.train_text_document.idx https://covaistorage.blob.core.windows.net/slumtest/megatron/ko_wiki.train_text_document.idx
else
    declare -a arr=("book" "daum_100" "everyone_corpus_spoken" "everyone_corpus_web" "everyone_corpus_written" "ko_petitions" "ko_wiki" "kopora_namuwiki" "naver_100" "naver_news_blog" "naver_news_culture" "naver_news_economy" "naver_news_politics" "naver_news_science" "naver_news_society" "naver_news_world")
    for i in "${arr[@]}"
    do
        cp /t2slurm/dataset/megatron/BIN/$i.train_text_document.bin $DIR/dataset/ #TODO: need to test
        cp /t2slurm/dataset/megatron/BIN/$i.train_text_document.idx $DIR/dataset/
    done
fi

mkdir -p $DIR/logs
mkdir -p $DIR/checkpoint
