#!/bin/bash
#SBATCH --job-name=convert_megatron_to_hf
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --ntasks-per-node=1
#SBATCH --output=logs/%j.%x.info.log
#SBATCH --error=logs/%j.%x.error.log

if [ $# -eq 0 ]; then
    MODEL_SIZE=125M
    POST_FIX=0.1.6
else
    MODEL_SIZE=$1
    POST_FIX=$2
fi
MODEL_PATH=$PWD/checkpoints/gpt3_${MODEL_SIZE}_${POST_FIX}
ITER_NUM=`cat ${MODEL_PATH}/latest_checkpointed_iteration.txt`
printf -v ITER "%07d" $ITER_NUM
LOG_PATH=$PWD/logs
ENROOT_IMAGE_PATH=$PWD/enroot_image

if [ -f tools/merge/args_models.sh ]; then
    source tools/merge/args_models.sh
else
    echo "No model arguments files"
    exit 1
fi

NUM_LAYER=$(eval "echo $((LAYER_NUM_${MODEL_SIZE}))")
HIDDEN_SIZE=$(eval "echo $((HIDDEN_SIZE_${MODEL_SIZE}))")
NUM_ATTENTION_HEADS=$(eval "echo $((NUM_ATTENTION_HEADS_${MODEL_SIZE}))")

echo "${MODEL_SIZE} MODEL THE LASTEST ITERATION: $ITER"
echo "${MODEL_SIZE} NUM_LAYER: $NUM_LAYER"
echo "${MODEL_SIZE} HIDDEN_SIZE: $HIDDEN_SIZE"
echo "${MODEL_SIZE} NUM_ATTENTION_HEADS: $NUM_ATTENTION_HEADS"

if [ -d ${MODEL_PATH}/merged ]; then
    CHECKPOINT_PATH=${MODEL_PATH}/merged
else
    CHECKPOINT_PATH=${MODEL_PATH}
fi
CHECKPOINT_PATH=${CHECKPOINT_PATH}/iter_${ITER}/mp_rank_00
CONFIG_FN=${CHECKPOINT_PATH}/model_config.json
echo "MODEL_PATH: $MODEL_PATH"
echo "CHECKPOINT_PATH: $CHECKPOINT_PATH"

run_cmd="export PYTHONPATH=$PWD:$PYTHONPATH && \
    python $PWD/tools/merge/build_hf_config.py $PWD/tools/merge/args_models.sh ${CONFIG_FN} ${MODEL_SIZE}
    python -u $PWD/tools/merge/convert_megatron_gpt2_checkpoint.py ${CHECKPOINT_PATH}/model_optim_rng.pt \
    --config_file ${CONFIG_FN}"

echo $run_cmd

if command -v srun &> /dev/null; then
    srun -l \
        --no-container-mount-home \
        --container-image="$ENROOT_IMAGE_PATH/megatron+22.11.sqsh" \
        --container-mounts="/t1data:/t1data" \
        --output=$LOG_PATH/%j.$SLURM_JOB_NAME.log \
        sh -c "$run_cmd"
else
    bash -c "$run_cmd"
fi
set +x
