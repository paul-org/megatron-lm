#!/bin/bash

#############################
# train environment setting
#############################

# clone Megatron-LM repo
DIR=$HOME/Megatron-LM
if [ ! -d "$DIR" ]; then
    cd $HOME
    git clone https://gitlab.tde.sktelecom.com/GLMMODEL/Megatron-LM.git
else
    echo "$DIR exists"
fi

# import and check enroot image
cd $DIR
TAG=22.11
DOCKER_IMAGE_COUNT=`docker images | grep megatron:$TAG | wc -l`
if [[ "$DOCKER_IMAGE_COUNT" = "0" ]]; then
    docker build --network=host --tag megatron:$TAG -f docker/Dockerfile docker/
else
    echo "megatron:$TAG images exists"
fi

ENROOT_IMAGE_PATH=$DIR/enroot_image
if [ ! -f "$ENROOT_IMAGE_PATH/megatron+$TAG.sqsh" ]; then
    echo "enroot import dockerd://megatron:$TAG"
    mkdir -p $ENROOT_IMAGE_PATH
    enroot import --output $ENROOT_IMAGE_PATH/megatron+$TAG.sqsh dockerd://megatron:$TAG
else
    echo "$ENROOT_IMAGE_PATH/megatron+$TAG.sqsh exists"
fi

# download pretrain data
# pretrain data is stored in /t1data/project/dataset

mkdir -p $DIR/logs
mkdir -p $DIR/checkpoint
mkdir -p $DIR/idx
