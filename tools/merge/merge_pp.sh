#!/bin/bash
#SBATCH --job-name=merge_pp
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --ntasks-per-node=1
#SBATCH --output=logs/%j.%x.info.log
#SBATCH --error=logs/%j.%x.error.log

if (( $# < 1 )); then
    echo "Usage: tools/merge/merge_pp.sh <model size> <data version>"
    exit 1
fi

MODEL_SIZE=$1
DATA_VERSION=$2

MODEL_PATH=$PWD/checkpoints/gpt3_${MODEL_SIZE}_${DATA_VERSION}
ITER_NUM=`cat ${MODEL_PATH}/latest_checkpointed_iteration.txt`
printf -v ITER "%07d" ${ITER_NUM}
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

TOTAL_SIZE=$(find ${MODEL_PATH}/iter_${ITER}/*/model_optim_rng.pt | wc -l)
PP_SIZE=$(find ${MODEL_PATH}/iter_${ITER}/*/model_optim_rng.pt | grep mp_rank_00 | wc -l)
TP_SIZE=$((TOTAL_SIZE/PP_SIZE))

echo "${MODEL_SIZE} MODEL THE LASTEST ITERATION: $ITER"
echo "${MODEL_SIZE} NUM_LAYER: $NUM_LAYER"
echo "${MODEL_SIZE} HIDDEN_SIZE: $HIDDEN_SIZE"
echo "${MODEL_SIZE} NUM_ATTENTION_HEADS: $NUM_ATTENTION_HEADS"
echo "${MODEL_SIZE} TP_SIZE: $TP_SIZE"
echo "${MODEL_SIZE} PP_SIZE: $PP_SIZE"

for value in [ $MODEL_SIZE $ITER $NUM_LAYER $HIDDEN_SIZE $NUM_ATTENTION_HEADS $TP_SIZE $PP_SIZE ];
do
    if [ -z $value ] || [ $value == 0 ]; then
        echo "Model arguement(${MODEL_SIZE}) should be checked"
        exit 1
    fi
done

if [ ${PP_SIZE} -eq 1 ]; then
    if [ -d ${MODEL_PATH}/pp_merged ]; then
        echo "Dir is already exists."
    else
        mkdir ${MODEL_PATH}/pp_merged
    fi

    cp -rf ${MODEL_PATH}/iter_${ITER} ${MODEL_PATH}/pp_merged/
    cp -f ${MODEL_PATH}/latest_checkpointed_iteration.txt ${MODEL_PATH}/pp_merged/
else
    # n PP_SIZE -> 1 PP_SIZE
    for mp_idx in $(seq 0 $((TP_SIZE - 1))); do
        PP_MODEL_PATH=''

        for pp_idx in $(seq 0 $((PP_SIZE - 1))); do
            PP_MODEL_PATH+=" ${MODEL_PATH}/iter_${ITER}/mp_rank_0${mp_idx}_00${pp_idx}/model_optim_rng.pt"
        done

        run_cmd="mkdir -p ${MODEL_PATH}/pp_merged/iter_${ITER}/mp_rank_0${mp_idx}/ &&
            echo ${ITER} > ${MODEL_PATH}/pp_merged/latest_checkpointed_iteration.txt &&
            PYTHONPATH=$PWD python -u $PWD/tools/merge/merge_pp_partitions.py \
            --num-layers $NUM_LAYER \
            --pipeline-model-parallel-size $PP_SIZE \
            --pipeline-model-paths $PP_MODEL_PATH \
            --output_model_path ${MODEL_PATH}/pp_merged/iter_${ITER}/mp_rank_0${mp_idx}/model_optim_rng.pt"

        echo $run_cmd

        if command -v srun &> /dev/null; then
            srun -l \
                --no-container-mount-home \
                --container-image="$ENROOT_IMAGE_PATH/megatron+23.08.sqsh" \
                --container-mounts="/t1data:/t1data" \
                --output=$LOG_PATH/%j.%x.log \
                sh -c "$run_cmd"
        else
            bash -c "$run_cmd"
        fi
    done
fi
