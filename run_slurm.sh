mkdir $PWD/logs

job_name="moe_sft"
run_cmd="sbatch --job-name ${job_name} ft_dryrun.sbatch"
echo "$run_cmd"
$run_cmd
wait


# job_name="moe_sft"
# run_cmd="sbatch --job-name ${job_name} sft_a3b.sh"
# echo "$run_cmd"
# $run_cmd
# wait
