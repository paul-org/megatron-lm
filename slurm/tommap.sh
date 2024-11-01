#!/bin/bash
#SBATCH --job-name=mmap
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --gpus-per-node=0
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=128
#SBATCH --output=logs/mmap/%j.%x.info.log
#SBATCH --error=logs/mmap/%j.%x.error.log

LOG_PATH=$PWD/logs/mmap
ENROOT_IMAGE_PATH=$PWD/enroot_image
TOK_PATH=/t1data/project/tokenizers/bbpe_100k_240801

o=`basename -s ".jsonl" $1`
run_cmd="python $PWD/tools/preprocess_data.py \
       --input $1 \
       --json-keys text \
       --output-prefix $PWD/mmap/train/$o \
       --tokenizer-type HuggingFaceTokenizer \
       --tokenizer-model $TOK_PATH \
       --workers $SLURM_CPUS_PER_TASK \
       --partitions 1 \
       --append-eod"

echo $run_cmd

srun -l \
	 --no-container-mount-home \
     --container-image="$ENROOT_IMAGE_PATH/megatron+24.10.sqsh" \
     --container-mounts="/t1data:/t1data,/tmp/enroot-data/user-$UID:/tmp" \
     --output=$LOG_PATH/%j.%x.log \
     sh -c "$run_cmd"

echo "done" $o
