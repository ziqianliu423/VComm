#!/usr/bin/env bash
# Syncs standalone `vcomm_pool/` to Lab-WG-130 & Lab-WG-131, compiles on RTX 6000D + ConnectX-7,
# and runs:
#   1) 2-node ConnectX-7 VA-based / Invariant-lkey+rkey hardware feasibility probe
#   2) Unified libvcomm_pool Mechanism-vs-Speedup (Opt 1..4) isolation benchmark
set -euo pipefail

HOST0="${HOST0:-Lab-WG-130}"
HOST1="${HOST1:-Lab-WG-131}"
MASTER_IP="${MASTER_IP:-192.168.2.5}"
GID_IDX="${GID_IDX:-3}"
REMOTE_DIR="/tmp/vcomm_pool_test"
CUDA_HOME="${CUDA_HOME:-/tmp/nccl_rdma_test/cuda128}"
GPU_ARCH="${GPU_ARCH:-sm_120}"
CXX_BIN="${CXX_BIN:-g++-14}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

echo "=== [1/4] Syncing vcomm_pool/ to ${HOST0} ==="
ssh -o BatchMode=yes "${HOST0}" "mkdir -p ${REMOTE_DIR}"
rsync -az --delete "${SCRIPT_DIR}/" "${HOST0}:${REMOTE_DIR}/"

echo "=== [2/4] Building libvcomm_pool.so & verification tests on ${HOST0} and staging binaries to ${HOST1} ==="
ssh -o BatchMode=yes "${HOST0}" \
  "make -C ${REMOTE_DIR} clean all CUDA_HOME=${CUDA_HOME} GPU_ARCH=${GPU_ARCH} CXX=${CXX_BIN}"
ssh -o BatchMode=yes "${HOST1}" "mkdir -p ${REMOTE_DIR}/build"
ssh -o BatchMode=yes "${HOST0}" "tar -czf - -C ${REMOTE_DIR}/build ." | \
  ssh -o BatchMode=yes "${HOST1}" "tar -xzf - -C ${REMOTE_DIR}/build"

echo "=== [3/4] Running ConnectX-7 Indirect MKey (Invariant lkey+rkey & VA-based) Hardware Probe (${HOST0} <-> ${HOST1}) ==="
ssh -o BatchMode=yes "${HOST0}" \
  "ulimit -l unlimited && LD_LIBRARY_PATH=${CUDA_HOME}/lib64:\$LD_LIBRARY_PATH ${REMOTE_DIR}/build/test_va_based_imkey --role server --ip ${MASTER_IP} --gid-index ${GID_IDX}" &
PID0=$!
sleep 1
ssh -o BatchMode=yes "${HOST1}" \
  "ulimit -l unlimited && LD_LIBRARY_PATH=/tmp/nccl_rdma_test/e2e_bundle/cuda:\$LD_LIBRARY_PATH ${REMOTE_DIR}/build/test_va_based_imkey --role client --ip ${MASTER_IP} --gid-index ${GID_IDX}"
wait "${PID0}"

echo "=== [4/4] Running Unified libvcomm_pool Mechanism-vs-Speedup Isolation Benchmark on ${HOST0} ==="
ssh -o BatchMode=yes "${HOST0}" \
  "ulimit -l unlimited && LD_LIBRARY_PATH=${CUDA_HOME}/lib64:\$LD_LIBRARY_PATH ${REMOTE_DIR}/build/test_unified_pool_e2e --ncomms 8 --channels 16 --symm-mb 4096 --iters 6 --gid-index ${GID_IDX}"
