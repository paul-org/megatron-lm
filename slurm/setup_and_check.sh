#!/bin/bash
DIR=$HOME/Megatron-LM
MODE=check $DIR/slurm/setup.sh
MODE=check sbatch $DIR/slurm/tidc.355M.nodes.1.gpu.2.sh
MODE=check sbatch $DIR/slurm/tidc.355M.nodes.2.gpu.2.sh
