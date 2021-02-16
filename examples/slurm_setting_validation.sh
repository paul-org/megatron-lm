#!/bin/sh
#############################
# train environment setting
#############################
#git clone Megatron-LM repo & tokenizer
cd $HOME
git clone https://github.com/SKT-LSL/Megatron-LM.git


#enroot import and image check
cd $HOME/Megatron-LM
docker build --tag megatron:0.2 -f docker/Dockerfile .
mkdir -p $HOME/enroot_image
sudo enroot import dockerd://megatron:0.2 

#slum test data download
mkdir -p $HOME/dataset  
wget -O $HOME/dataset/ko_wiki.train_text_document.bin https://covaistorage.blob.core.windows.net/slumtest/megatron/ko_wiki.train_text_document.bin
wget -O $HOME/dataset/ko_wiki.train_text_document.idx https://covaistorage.blob.core.windows.net/slumtest/megatron/ko_wiki.train_text_document.idx

#slurm job execution
sbatch $HOME/Megatron-LM/examples/slurm_train_single_node.sh
sbatch $HOME/Megatron-LM/examples/slurm_train_multi_node.sh
