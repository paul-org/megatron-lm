export UCX_TLS=rc
export NCCL_IGNORE_CPU_AFFINITY=1
export NCCL_SOCKET_IFNAME=bond0
export NCCL_MIN_NCHANNELS=16
export NCCL_BUFFSIZE=4194304

export MOUNT="/t1data/com-lib/nvidia/hpcx/hpcx-v2.10-gcc-MLNX_OFED_LINUX-5-redhat8-cuda11-gdrcopy2-nccl2.11-x86_64:/opt/hpcx,/t1data:/t1data,/tmp/enroot-data/user-$UID:/tmp"
export RUN_PREFIX=". /opt/hpcx/hpcx-init.sh && hpcx_load && "