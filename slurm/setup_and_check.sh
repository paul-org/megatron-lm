#!/bin/bash
MODE=check $HOME/Megatron-LM/examples/slurm_setup.sh
MODE=check sbatch $HOME/Megatron-LM/examples/slurm_train_single_node.sh
