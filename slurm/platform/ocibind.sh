#! /bin/bash
set -x 
set -euo pipefail

echo "LOCAL_RANK=$LOCAL_RANK"
echo "SLURM_LOCALID=$SLURM_LOCALID"
case ${SLURM_LOCALID} in

        0) exec numactl --cpunodebind=3  "${@}" ;;
        1) exec numactl --cpunodebind=3  "${@}" ;;
        2) exec numactl --cpunodebind=1  "${@}" ;;
        3) exec numactl --cpunodebind=1  "${@}" ;;
        4) exec numactl --cpunodebind=7  "${@}" ;;
        5) exec numactl --cpunodebind=7  "${@}" ;;
        6) exec numactl --cpunodebind=5  "${@}" ;;
        7) exec numactl --cpunodebind=5  "${@}" ;;
esac
