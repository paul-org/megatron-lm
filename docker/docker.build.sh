TAG="22.03"
ENROOT_IMAGE_PATH="$HOME/Megatron-LM/enroot_image"

docker rmi -f megatron:$TAG > /dev/null

cp ../tasks_kogpt/requirements.txt .
docker build --no-cache -t megatron:$TAG -f Dockerfile .
rm requirements.txt

rm -f $ENROOT_IMAGE_PATH/megatron+$TAG.sqsh
enroot import --output $ENROOT_IMAGE_PATH/megatron+$TAG.sqsh dockerd://megatron:$TAG
