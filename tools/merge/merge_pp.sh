#!/bin/bash
#SBATCH --job-name=rev_merge_pp
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --ntasks-per-node=1
#SBATCH --output=logs/%j.%x.info.log
#SBATCH --error=logs/%j.%x.error.log


MODEL_SIZE=1B
ITER=0071985
MODEL_PATH=$PWD/checkpoints/gpt3_1B_0.1.6
LOG_PATH=$PWD/logs
ENROOT_IMAGE_PATH=$PWD/enroot_image
MP_SIZE=4
PP_SIZE=2

if [ -f tools/merge/args_models.sh ]; then
    source tools/merge/args_models.sh
else
    echo "No model arguments files"
    exit 1
fi

NUM_LAYER=`eval "echo \$((LAYER_NUM_${MODEL_SIZE}))"`
HIDDEN_SIZE=`eval "echo \$((HIDDEN_SIZE_${MODEL_SIZE}))"`
NUM_ATTENTION_HEADS=`eval "echo \$((NUM_ATTENTION_HEADS_${MODEL_SIZE}))"`

echo "${MODEL_SIZE} NUM_LAYER: $NUM_LAYER"
echo "${MODEL_SIZE} HIDDEN_SIZE: $HIDDEN_SIZE"
echo "${MODEL_SIZE} NUM_ATTENTION_HEADS: $NUM_ATTENTION_HEADS"


# n PP_SIZE -> 1 PP_SIZE
for mp_idx in $(seq 0 $((MP_SIZE - 1))); do
    PP_MODEL_PATH=''

    for pp_idx in $(seq 0 $((PP_SIZE - 1))); do
        PP_MODEL_PATH+=" ${MODEL_PATH}/iter_${ITER}/mp_rank_0${mp_idx}_00${pp_idx}/model_optim_rng.pt"
    done

    run_cmd="mkdir -p ${MODEL_PATH}/pp_merged/iter_${ITER}/mp_rank_0${mp_idx}/ &&
        echo ${ITER} > ${MODEL_PATH}/pp_merged/latest_checkpointed_iteration.txt &&
        python -u $PWD/tools/merge/merge_pp_partitions.py \
        --num-layers $NUM_LAYER \
        --pipeline-model-parallel-size $PP_SIZE \
        --pipeline-model-paths $PP_MODEL_PATH \
        --output_model_path ${MODEL_PATH}/pp_merged/iter_${ITER}/mp_rank_0${mp_idx}/model_optim_rng.pt"

    echo $run_cmd

    # bash -c "$run_cmd"

    srun -l \
        --container-image="$ENROOT_IMAGE_PATH/megatron+21.05-py3.sqsh" \
        --container-mounts="/t2slurm:/t2slurm" \
        --output=$LOG_PATH/%j.merge.e$EPOCHS.log \
        sh -c "$run_cmd"
done
