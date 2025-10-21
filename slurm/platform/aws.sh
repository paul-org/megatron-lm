# P5en.48xlarge required
export NCCL_SOCKET_IFNAME=en
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export NCCL_IGNORE_CPU_AFFINITY=1

export NCCL_DEBUG=INFO

export FI_PROVIDER=efa
export FI_EFA_FORK_SAFE=1

### Increase the send queue depth and can turn NCCL communications into non-blocking.
### https://www.usenix.org/system/files/atc23-choi.pdf
export NCCL_BUFFSIZE=16777216
export NCCL_MIN_NCHANNELS=32
### Improve performance by increasing buffer size for Send/Recv, Gather, Scatter and Alltoall communications
### https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/p2p.html
export NCCL_P2P_NET_CHUNKSIZE=1048576

export FI_EFA_USE_HUGE_PAGE=0

export MOUNT="/t1data:/t1data"
export RUN_PREFIX=""
