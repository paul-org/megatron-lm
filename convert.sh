job_id=$1
model_size=${2:-"A3B"}
mode=${3:-"sft"}
iter=${4:-""}
script_dir=tools/checkpoint/distributed_checkpoints_convertor/scripts/qwen3

# Convert iteration to 7-digit format with leading zeros
if [ -n "$iter" ]; then
    # Convert to integer first (removes leading zeros if any)
    iter_int=$(($iter))
    # Format to 7 digits with leading zeros
    iter_formatted=$(printf "%07d" $iter_int)
    iter_formatted="iter_$iter_formatted"
    echo "Using iteration: $iter_formatted"
else
    echo "No iteration specified, using latest checkpoint"
    iter_formatted=""
fi


if [ "$model_size" == "A3B" ]; then
    if [[ -n $iter_formatted ]]; then
        convert_job_id=$(sbatch ${script_dir}/sbatch_run_8xH20.sh A3B ${PWD}/checkpoints/$job_id.qwen3-A3B_${mode}.align/$iter_formatted /t1data/project/alignment/models2/A.X_4.5_light_521214_3ep | awk '{print $4}')
    else
        convert_job_id=$(sbatch ${script_dir}/sbatch_run_8xH20.sh A3B ${PWD}/checkpoints/$job_id.qwen3-A3B_${mode}.align /t1data/project/alignment/models2/A.X_4.5_light_521214_3ep | awk '{print $4}')
    fi
elif [ "$model_size" == "A22B" ]; then
    if [[ -n $iter_formatted ]]; then
        convert_job_id=$(sbatch ${script_dir}/sbatch_run_16xH20.sh A22B ${PWD}/checkpoints/$job_id.qwen3-A22B_${mode}.align/$iter_formatted /t1data/project/alignment/models2/A.X_4.5_A22B_525476 | awk '{print $4}')
    else
        convert_job_id=$(sbatch ${script_dir}/sbatch_run_16xH20.sh A22B ${PWD}/checkpoints/$job_id.qwen3-A22B_${mode}.align /t1data/project/alignment/models2/A.X_4.5_A22B_525476 | awk '{print $4}')
    fi
else
    echo "Invalid model size: $model_size"
    exit 1
fi

echo "convert job id: $convert_job_id"

post_fix=${PWD}/checkpoints/${job_id}.qwen3-${model_size}_${mode}.align
if [[ -n $iter_formatted ]]; then
    origin_path=${post_fix}/$iter_formatted/hf
    new_path=${post_fix}/A.X_4.5_${model_size}_${job_id}_${iter_formatted}
else
    origin_path=${post_fix}/hf
    new_path=${post_fix}/A.X_4.5_${model_size}_${job_id}
fi

echo $origin_path
mkdir -p $(dirname $new_path)
echo $new_path

# sbatch가 완료된 후 mv 명령 실행
sbatch --time=30 --dependency=afterok:$convert_job_id --wrap="mv ${origin_path} ${new_path}; echo 'Renamed checkpoint directory from ${origin_path} to ${new_path}'"