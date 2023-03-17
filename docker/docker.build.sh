TAG="22.11"
ENROOT_IMAGE_PATH="$HOME/Megatron-LM/enroot_image"

docker rmi -f megatron:$TAG > /dev/null

docker build --no-cache -t megatron:$TAG -f Dockerfile .

rm -f $ENROOT_IMAGE_PATH/megatron+$TAG.sqsh
enroot import --output $ENROOT_IMAGE_PATH/megatron+$TAG.sqsh dockerd://megatron:$TAG
