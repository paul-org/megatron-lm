#!/bin/bash
#SBATCH --job-name=inference_hf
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

if [ -d ${MODEL_PATH}/merged ]; then
    CHECKPOINT_PATH=${MODEL_PATH}/merged
else
    CHECKPOINT_PATH=${MODEL_PATH}
fi

run_cmd="export PYTHONPATH=$PWD:$PYTHONPATH && \
    /opt/conda/bin/python -u $PWD/tools/merge/inference_hf_gpt.py --tok_path=$PWD/tokenizer/kogpt_2021.8.6_tokenizer-102400.json --hf_model_path=${CHECKPOINT_PATH}/iter_${ITER}/mp_rank_00/"

echo $run_cmd

if command -v srun &> /dev/null; then
    srun -l \
        --container-image="$ENROOT_IMAGE_PATH/megatron+22.03.sqsh" \
        --container-mounts="/t1data:/t1data" \
        --output=$LOG_PATH/%j.$SLURM_JOB_NAME.log \
        sh -c "$run_cmd"
else
    bash -c "$run_cmd"
fi
set +x
