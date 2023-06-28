#!/bin/bash
#SBATCH --job-name=mmap
#SBATCH --nodes=1
#SBATCH --gpus-per-node=8
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=120
#SBATCH --output=logs/mmap/%j.%x.info.log
#SBATCH --error=logs/mmap/%j.%x.error.log
 
LOG_PATH=$PWD/logs/mmap
ENROOT_IMAGE_PATH=$PWD/enroot_image
TOK_PATH=/t1data/project/tokenizers/bbpe_100k_230519/tokenizer.json
 
o=`basename -s ".jsonl" $1`
run_cmd="python $PWD/tools/preprocess_data_ko.py \
       --input $1 \
       --json-keys text \
       --output-prefix $PWD/mmap/train/$o \
       --dataset-impl mmap \
       --tokenizer-type HFTokenizer \
       --vocab-file $TOK_PATH \
       --workers $SLURM_CPUS_PER_TASK \
       --fast-tokenizing \
       --chunk-size $SLURM_CPUS_PER_TASK \
       --append-eod"
 
echo $run_cmd
 
srun -l \
	 --no-container-mount-home \
     --container-image="$ENROOT_IMAGE_PATH/megatron+22.11.sqsh" \
     --container-mounts="/t1data:/t1data,/tmp/enroot-data/user-$UID:/tmp" \
     --output=$LOG_PATH/%j.%x.log \
     sh -c "$run_cmd"