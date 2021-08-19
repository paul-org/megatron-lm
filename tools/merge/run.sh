if [ $# -eq 0 ]; then
    echo "No argument supplied"
else
    MODEL_SIZE=$1
    POST_FIX=$2

    ./tools/merge/merge_pp.sh ${MODEL_SIZE} ${POST_FIX}
    ./tools/merge/merge_tp.sh ${MODEL_SIZE} ${POST_FIX}
    ./tools/merge/convert_megatron_to_hf.sh ${MODEL_SIZE} ${POST_FIX}
    ./tools/merge/inference_hf.sh ${MODEL_SIZE} ${POST_FIX}
fi
