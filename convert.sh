job_id=$1
model_size=${2:-"A3B"}
script_dir=tools/checkpoint/distributed_checkpoints_convertor/scripts/qwen3

if [ "$model_size" == "A3B" ]; then
    convert_job_id=$(sbatch ${script_dir}/sbatch_run_8xH20.sh A3B ${PWD}/checkpoints/$job_id.qwen3-A3B_sft.align /sas_data/models/A.X/A.X_4.5_base_A3B_r250915 | awk '{print $4}')
elif [ "$model_size" == "A22B" ]; then
    convert_job_id=$(sbatch ${script_dir}/sbatch_run_16xH20.sh A22B ${PWD}/checkpoints/$job_id.qwen3-A22B_sft.align /sas_data/models/A.X/A.X_4.5_base_A22B_r250919 | awk '{print $4}')
else
    echo "Invalid model size: $model_size"
    exit 1
fi

post_fix=${PWD}/checkpoints/${job_id}.qwen3-${model_size}_sft.align/
origin_path=${post_fix}/hf
new_path=${post_fix}/A.X_4.5_${model_size}_${job_id}

# sbatch가 완료된 후 mv 명령 실행
sbatch --time=30 --dependency=afterok:$convert_job_id --wrap="mv ${origin_path} ${new_path}; echo 'Renamed checkpoint directory from ${origin_path} to ${new_path}'"