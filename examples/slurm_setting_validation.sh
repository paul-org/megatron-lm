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
#sudo enroot create --name megatron+0.2 $HOME/enroot_image/megatron+0.2.sqsh 

#download tokenizer 
wget -O $HOME/Megatron-LM/tools/kogpt2.2.2_tokenizer-51200-balanced_x10.json https://raw.githubusercontent.com/SKT-LSL/kogpt3-preprocessing/main/kogpt3_preprocessing/tokenizers/models/kogpt2.2.2_tokenizer-51200-balanced_x10.json\?token\=ACW27RVWYLPLNDCV6VSOEW3AFOEDA

#slum test data download
mkdir -p $HOME/dataset  
wget -O $HOME/dataset/ko_wiki.train_text_document.bin https://covaistorage.blob.core.windows.net/slumtest/megatron/ko_wiki.train_text_document.bin
wget -O $HOME/dataset/ko_wiki.train_text_document.idx https://covaistorage.blob.core.windows.net/slumtest/megatron/ko_wiki.train_text_document.idx

#slurm job execution
sbatch $HOME/Megatron-LM/slurm_train_single_node.sh
sbatch $HOME/Megatron-LM/slurm_train_multi_node.sh