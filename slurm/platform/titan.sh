export UCX_TLS=rc
export NCCL_IB_ADAPTIVE_ROUTING=1
export NCCL_IB_SL=1
export NCCL_IGNORE_CPU_AFFINITY=1
export NCCL_SOCKET_IFNAME=bond0
export NCCL_MIN_NCHANNELS=1
export NCCL_BUFFSIZE=4194304

export MOUNT="/t1data:/t1data,/sas_data:/sas_data,/tmp/enroot-data/user-$UID:/tmp"
export RUN_PREFIX=""
