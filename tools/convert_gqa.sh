#!/bin/bash
# Usage: sh tools/convert_gqa.sh <model_path> <output_path>

MODEL_PATH=$1
echo "MODEL_PATH=" $MODEL_PATH
ITER_NUM=`cat ${MODEL_PATH}/latest_checkpointed_iteration.txt`
printf -v ITER "%07d" ${ITER_NUM}
TOTAL_SIZE=$(find ${MODEL_PATH}/iter_${ITER}/*/model_optim_rng.pt | wc -l)
PP_SIZE=$(find ${MODEL_PATH}/iter_${ITER}/*/model_optim_rng.pt | grep mp_rank_00 | wc -l)
TP_SIZE=$((TOTAL_SIZE/PP_SIZE))

cd $HOME/Megatron-LM
echo "OUTPUT_PATH=" $2
mkdir -p $2

cp ${MODEL_PATH}/latest_checkpointed_iteration.txt $2
cp ${MODEL_PATH}/settings.json $2

export PYTHONPATH=$HOME/Megatron-LM
for mp_idx in $(seq 0 $((TP_SIZE - 1))); do
    mkdir -p $2/iter_${ITER}/mp_rank_0${mp_idx}/
    python tools/convert_gqa.py --model ${MODEL_PATH}/iter_${ITER}/mp_rank_0${mp_idx}/model_optim_rng.pt --output $2/iter_${ITER}/mp_rank_0${mp_idx}/model_optim_rng.pt --num_query_groups 4
done
