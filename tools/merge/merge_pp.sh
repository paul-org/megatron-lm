#!/bin/bash
#SBATCH --job-name=merge_pp
#SBATCH --nodes=1
#SBATCH --gpus-per-node=4
#SBATCH --ntasks-per-node=4
#SBATCH --output=logs/%j.%x.info.log
#SBATCH --error=logs/%j.%x.error.log

# iter
iter=0095980
model_path=$PWD/checkpoints/gpt3_1B_0.1.6

LOG_PATH=$PWD/logs
ENROOT_IMAGE_PATH=$PWD/enroot_image

# k pp -> 1 pp
# mp_00
for mp_idx in {00..03}
do
    run_cmd="mkdir -p ${model_path}/pp_merged/iter_${iter}/mp_rank_${mp_idx}/ &&
        echo ${iter} > ${model_path}/pp_merged/latest_checkpointed_iteration.txt &&
        python -u $PWD/tools/merge/merge_pp_partitions.py \
        --first_model_path ${model_path}/iter_${iter}/mp_rank_${mp_idx}_000/model_optim_rng.pt \
        --second_model_path ${model_path}/iter_${iter}/mp_rank_${mp_idx}_001/model_optim_rng.pt \
        --output_model_path ${model_path}/pp_merged/iter_${iter}/mp_rank_${mp_idx}/model_optim_rng.pt"
    echo $run_cmd
    srun -l \
        --container-image="$ENROOT_IMAGE_PATH/megatron+21.05-py3.sqsh" \
        --container-mounts="/t2slurm:/t2slurm" \
        --output=$LOG_PATH/%j.merge.e$EPOCHS.log \
        sh -c "$run_cmd"
done
