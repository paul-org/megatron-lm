job_id=$1
model_size=A3B
script_dir=tools/checkpoint/distributed_checkpoints_convertor/scripts/qwen3

convert_job_id=$(sbatch ${script_dir}/sbatch_run_8xH20.sh A3B ${PWD}/checkpoints/$job_id.qwen3-A3B_sft.align /sas_data/models/A.X/A.X_4.5_base_A3B_r250915 | awk '{print $4}')

post_fix=${PWD}/checkpoints/${job_id}.qwen3-${model_size}_sft.align/
origin_path=${post_fix}/hf
new_path=${post_fix}/A.X_4.5_${model_size}_${job_id}

# sbatch가 완료된 후 mv 명령 실행
sbatch --time=30 --dependency=afterok:$convert_job_id --wrap="mv ${origin_path} ${new_path}; echo 'Renamed checkpoint directory from ${origin_path} to ${new_path}'"