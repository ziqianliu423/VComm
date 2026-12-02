#!/usr/bin/env bash
# One-command builder for VComm-NCCL (libnccl.so.2.32.7) and all 4 evaluation benchmarks.
# Example:
#   CUDA_HOME=/usr/local/cuda GPU_ARCH=sm_120 CXX=g++-14 bash scripts/build_vcomm.sh

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
if [ ! -x "${CUDA_HOME}/bin/nvcc" ]; then
  for cand in /usr/local/cuda-12.9 /usr/local/cuda-12.8 /usr/local/cuda-12* /usr/local/cuda* /tmp/nccl_rdma_test/cuda128; do
    if [ -x "${cand}/bin/nvcc" ]; then
      CUDA_HOME="${cand}"
      break
    fi
  done
  if [ ! -x "${CUDA_HOME}/bin/nvcc" ] && command -v nvcc >/dev/null 2>&1; then
    CUDA_HOME="$(cd "$(dirname "$(command -v nvcc)")/.." && pwd)"
  fi
fi

CXX="${CXX:-g++}"
if ! command -v "${CXX}" >/dev/null 2>&1; then
  for cxx_cand in g++ g++-13 g++-12 g++-11 g++-14 /tmp/gcc14_common/g++; do
    if command -v "${cxx_cand}" >/dev/null 2>&1 || [ -x "${cxx_cand}" ]; then
      CXX="${cxx_cand}"
      break
    fi
  done
fi

EXTRA_CXXFLAGS="${EXTRA_CXXFLAGS:-}"
EXTRA_NVCCFLAGS="${EXTRA_NVCCFLAGS:-}"
EXTRA_INC_FLAGS="${EXTRA_INC_FLAGS:-}"
EXTRA_LDFLAGS="${EXTRA_LDFLAGS:-}"

# Negotiate nvcc <-> host g++ compatibility automatically
PROBE_OBJ="/tmp/.vcomm_nvcc_probe_$$.o"
if ! "${CUDA_HOME}/bin/nvcc" -ccbin "${CXX}" ${EXTRA_NVCCFLAGS} -x cu -c /dev/null -o "${PROBE_OBJ}" >/dev/null 2>&1; then
  if "${CUDA_HOME}/bin/nvcc" -ccbin "${CXX}" ${EXTRA_NVCCFLAGS} -allow-unsupported-compiler -x cu -c /dev/null -o "${PROBE_OBJ}" >/dev/null 2>&1; then
    EXTRA_NVCCFLAGS="${EXTRA_NVCCFLAGS:+$EXTRA_NVCCFLAGS }-allow-unsupported-compiler"
    echo ">>> [build_vcomm] Enabled -allow-unsupported-compiler for CXX=${CXX}"
  else
    for cxx_cand in g++-13 g++-12 g++-11 g++-14 /tmp/gcc14_common/g++; do
      if (command -v "${cxx_cand}" >/dev/null 2>&1 || [ -x "${cxx_cand}" ]) && \
         "${CUDA_HOME}/bin/nvcc" -ccbin "${cxx_cand}" ${EXTRA_NVCCFLAGS} -allow-unsupported-compiler -x cu -c /dev/null -o "${PROBE_OBJ}" >/dev/null 2>&1; then
        CXX="${cxx_cand}"
        EXTRA_NVCCFLAGS="${EXTRA_NVCCFLAGS:+$EXTRA_NVCCFLAGS }-allow-unsupported-compiler"
        echo ">>> [build_vcomm] Switched CUDA host compiler to CXX=${CXX}"
        break
      fi
    done
  fi
fi
rm -f "${PROBE_OBJ}"

GPU_ARCH="${GPU_ARCH:-sm_90}"
JOBS="${JOBS:-$(nproc 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 16)}"

COMPUTE_ARCH="${GPU_ARCH/sm_/compute_}"
NVCC_GENCODE="${NVCC_GENCODE:--gencode=arch=${COMPUTE_ARCH},code=${GPU_ARCH}}"

# ---------------------------------------------------------------------------
# Incremental-build accelerators
#
# NCCL's device build regenerates several hundred `.cu` translation units whenever
# `src/device/generate.py` looks newer than the generated tree. `git checkout` /
# `git reset --hard` rewrite that file's mtime even when its CONTENT is unchanged,
# which silently turns a 40-file host-only rebuild into a ~1000-unit full device
# rebuild (20-40 min). Two independent defences below:
#
#   1. Gensrc stamp: hash the generators + their inputs. If the hash matches the
#      stamp left by the previous build, the generated sources are bit-identical,
#      so re-touch them to make them newer than the generators and let make skip
#      the device TUs entirely.
#   2. ccache: when the device build DOES have to run, reuse identical nvcc
#      invocations across rebuilds (`CCACHE_SLOPPINESS=time_macros` keeps the
#      __TIME__-based git version header from breaking the cache key).
#
# Set VCOMM_FAST_BUILD=0 to disable both and get the stock behaviour.
# ---------------------------------------------------------------------------
FAST_BUILD="${VCOMM_FAST_BUILD:-1}"
NCCL_SRC_DIR="${ROOT_DIR}/vcomm_nccl/src"
NCCL_DEVICE_DIR="${NCCL_SRC_DIR}/device"
NCCL_OBJDIR="${ROOT_DIR}/vcomm_nccl/build/obj"

hash_files() {
  # Content hash over the given files. Directory args are walked so that renaming or
  # editing any source below them changes the digest. Writes to a temp file instead of
  # streaming through a pipeline so that edits are never lost when the caller pipes it.
  local out tmpw
  tmpw="$(mktemp "${TMPDIR:-/tmp}/vcomm_hash.XXXXXX")"
  : > "${tmpw}"
  for arg in "$@"; do
    if [ -d "${arg}" ]; then
      find "${arg}" -type f \( -name '*.py' -o -name '*.h' -o -name '*.cuh' -o -name '*.cu' -o -name '*.cc' -o -name '*.cpp' \) |
        LC_ALL=C sort | while IFS= read -r f; do
          printf '%s ' "${f#"${arg}/"}" >> "${tmpw}"
          cat "${f}" >> "${tmpw}"
        done
    elif [ -f "${arg}" ]; then
      cat "${arg}" >> "${tmpw}"
    fi
  done
  # `sha256sum` prefixes the digest with a backslash when the temp filename needs
  # escaping; keep hex characters only so the digest is stable across TMPDIR layouts.
  out="$(sha256sum "${tmpw}" | awk '{print $1}' | tr -cd '0-9a-f')"
  rm -f "${tmpw}"
  echo "${out}"
}

prepare_device_gensrc() {
  [ "${FAST_BUILD}" = "1" ] || return 0
  [ -d "${NCCL_DEVICE_DIR}" ] || return 0

  local gensrc_dir stamp_file cur_hash old_hash
  gensrc_dir="${NCCL_OBJDIR}/gensrc"
  # Stamped outside obj/ so that `CLEAN_BUILD_OBJS=1` does not lose the record.
  stamp_file="${ROOT_DIR}/vcomm_nccl/build/.gensrc_content_hash"

  # Only the generators decide the generated content; headers are handled by the
  # regular .d dependency files, so they must NOT be part of this hash.
  cur_hash="$(hash_files \
      "${NCCL_DEVICE_DIR}/generate.py" \
      "${NCCL_DEVICE_DIR}/symmetric/generate.py" \
      "${NCCL_DEVICE_DIR}/general/generate.py" 2>/dev/null || echo none)"
  old_hash="$(cat "${stamp_file}" 2>/dev/null || echo none)"

  if [ "${cur_hash}" = "${old_hash}" ] && [ -f "${gensrc_dir}/rules.mk" ]; then
    # Generated sources are bit-identical to last time. `make -C device` compares the
    # gensrc DIRECTORY mtime against generate.py, so touching the directory (not its
    # contents, which would invalidate every .o) is enough to skip regeneration, and
    # the existing .o files stay newer than the .cu sources.
    touch "${gensrc_dir}"
    [ -d "${gensrc_dir}/symmetric" ] && touch "${gensrc_dir}/symmetric"
    [ -d "${gensrc_dir}/general" ] && touch "${gensrc_dir}/general"
    echo ">>> [build_vcomm] gensrc generators unchanged (${cur_hash:0:12}) -> reusing generated device sources"
    return 0
  fi

  echo ">>> [build_vcomm] gensrc generators changed -> device kernels will be regenerated"
  mkdir -p "$(dirname "${stamp_file}")"
  printf '%s\n' "${cur_hash}" > "${stamp_file}"
  return 0
}

setup_ccache_wrappers() {
  [ "${FAST_BUILD}" = "1" ] || return 0
  command -v ccache >/dev/null 2>&1 || {
    echo ">>> [build_vcomm] ccache not installed -> skipping compiler cache (apt-get install -y ccache to enable)"
    return 0
  }
  # Keep wrappers out of build/obj: that directory is wiped by a clean rebuild.
  local wrapdir="${ROOT_DIR}/vcomm_nccl/build/.ccache-wrappers"
  mkdir -p "${wrapdir}"
  # Only nvcc is wrapped: passing a wrapper as `-ccbin` breaks the host compiler's
  # own exe-name detection (gcc looks for its real path to locate liblto_plugin).
  local real_nvcc
  real_nvcc="${CUDA_HOME}/bin/nvcc"
  cat > "${wrapdir}/nvcc" <<WRAP
#!/bin/sh
export CCACHE_SLOPPINESS="\${CCACHE_SLOPPINESS:-time_macros,include_file_ctime,include_file_mtime}"
export CCACHE_NOHASHDIR=1
exec ccache "${real_nvcc}" "\$@"
WRAP
  chmod +x "${wrapdir}/nvcc"
  NVCC_OVERRIDE="${wrapdir}/nvcc"
  export CCACHE_DIR="${CCACHE_DIR:-${ROOT_DIR}/vcomm_nccl/build/.ccache}"
  echo ">>> [build_vcomm] ccache enabled for nvcc (cache=${CCACHE_DIR})"
  ccache -z >/dev/null 2>&1 || true
}

# ---------------------------------------------------------------------------
# Per-component up-to-date checks.
#
# Re-running setup after a `git pull` that touched nothing under a component used to
# rebuild that component from scratch. Each component now carries its own content
# stamp: identical inputs + existing output => skip the make invocation entirely.
# A stamp is only trusted when the corresponding artifact already exists, so a
# missing/cleaned output always rebuilds.
# ---------------------------------------------------------------------------
component_ok() {
  # component_ok <stamp-name> <hash> <artifact>...
  local name="$1" hash="$2" art
  shift 2
  for art in "$@"; do [ -e "${art}" ] || return 1; done
  [ "${hash}" = "$(cat "${ROOT_DIR}/vcomm_nccl/build/.stamp_${name}" 2>/dev/null || echo none)" ]
}

record_component() {
  mkdir -p "${ROOT_DIR}/vcomm_nccl/build"
  printf '%s\n' "$2" > "${ROOT_DIR}/vcomm_nccl/build/.stamp_$1"
}

POOL_HASH="$(hash_files "${ROOT_DIR}/vcomm_pool/src" "${ROOT_DIR}/vcomm_pool/include" 2>/dev/null || echo none)"
# Only the host translation units: device kernels are covered by the gensrc stamp, and
# `device/` also holds the CMake files that a checkout rewrites without changing meaning.
NCCL_HOST_HASH="$(
  find "${ROOT_DIR}/vcomm_nccl/src" -type f \( -name '*.cc' -o -name '*.h' -o -name '*.cpp' \) \
    -not -path '*/device/*' | LC_ALL=C sort | while read -r f; do
      printf '%s ' "${f#"${ROOT_DIR}/vcomm_nccl/src/"}"; cat "${f}"
    done | sha256sum | awk '{print $1}'
)"
PYHOOK_HASH="$(hash_files "${ROOT_DIR}/python/vcomm/csrc" 2>/dev/null || echo none)"
# libnccl links against libvcomm_pool and the python hooks link against both, so the
# three are one dependency chain: all up to date, or rebuild the chain in order.
SKIP_ALL=0
if [ "${FAST_BUILD}" = "1" ] && \
   component_ok pool "${POOL_HASH}" "${ROOT_DIR}/vcomm_pool/build/libvcomm_pool.so" && \
   component_ok nccl "${NCCL_HOST_HASH}" "${ROOT_DIR}/vcomm_nccl/build/lib/libnccl.so.2.32.7" && \
   component_ok pyhook "${PYHOOK_HASH}" "${ROOT_DIR}/python/vcomm/lib/libvcomm_pg_hook.so"; then
  SKIP_ALL=1
fi

if [ "${VCOMM_CHECK_UPTODATE:-0}" = "1" ]; then
  # Used by setup_tencent_h20_node.sh to skip the whole installer in a few seconds.
  # Pure query: no stamp is written, no wrapper is created.
  if [ "${SKIP_ALL}" = "1" ]; then
    echo "[build_vcomm] all C++/CUDA components up to date -> nothing to rebuild"
    exit 0
  fi
  echo "[build_vcomm] rebuild required (pool/nccl/pyhook content changed or artifacts missing)"
  exit 1
fi

prepare_device_gensrc
setup_ccache_wrappers

# `--threads` lets one nvcc compile its PTX and SASS stages concurrently; it is a
# pure throughput win on machines with more cores than -j slots can usefully fill.
NVCC_THREADS="${VCOMM_NVCC_THREADS:-2}"
if [ "${NVCC_THREADS}" -gt 1 ] 2>/dev/null; then
  EXTRA_NVCCFLAGS="${EXTRA_NVCCFLAGS:+$EXTRA_NVCCFLAGS }-t ${NVCC_THREADS}"
fi
# common.mk declares `NVCC ?= $(CUDA_HOME)/bin/nvcc`, so it can be overridden per make
# invocation; passing it on the command line also propagates to the recursive device make.
NVCC_MAKE_ARGS=()
if [ -n "${NVCC_OVERRIDE:-}" ]; then
  NVCC_MAKE_ARGS+=("NVCC=${NVCC_OVERRIDE}")
fi

if [ "${SKIP_ALL}" = "1" ]; then
  echo "=== [1-3/4] libvcomm_pool.so + libnccl.so + python hooks up to date (pool=${POOL_HASH:0:12} host=${NCCL_HOST_HASH:0:12}) -> skipped ==="
else
echo "=== [1/4] Building Standalone libvcomm_pool.so (CUDA_HOME=${CUDA_HOME}, ARCH=${GPU_ARCH}, CXX=${CXX}) ==="
make -C "${ROOT_DIR}/vcomm_pool" all \
  CUDA_HOME="${CUDA_HOME}" \
  GPU_ARCH="${GPU_ARCH}" \
  CXX="${CXX}" \
  EXTRA_CXXFLAGS="${EXTRA_CXXFLAGS}" \
  EXTRA_NVCCFLAGS="${EXTRA_NVCCFLAGS}" \
  EXTRA_LDFLAGS="${EXTRA_LDFLAGS}"
record_component pool "${POOL_HASH}"

echo "=== [2/4] Building Thin-Adapter VComm-NCCL (CUDA_HOME=${CUDA_HOME}, ARCH=${GPU_ARCH}, JOBS=${JOBS}) ==="
make -C "${ROOT_DIR}/vcomm_nccl" -j "${JOBS}" src.build \
  ${NVCC_MAKE_ARGS[@]+"${NVCC_MAKE_ARGS[@]}"} \
  VCOMM_POOL_DIR="${ROOT_DIR}/vcomm_pool" \
  CUDA_HOME="${CUDA_HOME}" \
  CXX="${CXX}" \
  NVCC_GENCODE="${NVCC_GENCODE}" \
  EXTRA_NVCCFLAGS="${EXTRA_NVCCFLAGS}"
cp -f "${ROOT_DIR}/vcomm_pool/build/libvcomm_pool.so" "${ROOT_DIR}/vcomm_nccl/build/lib/libvcomm_pool.so"
record_component nccl "${NCCL_HOST_HASH}"

echo "=== [3/4] Building VComm Python Runtime Hooks (libvcomm_pg_hook.so + libvcomm_symm_ep.so) ==="
make -C "${ROOT_DIR}/python/vcomm" -j 2 all \
  CUDA_HOME="${CUDA_HOME}" \
  NCCL_HOME="${ROOT_DIR}/vcomm_nccl/build" \
  VCOMM_POOL_DIR="${ROOT_DIR}/vcomm_pool" \
  CXX="${CXX}" \
  EXTRA_CXXFLAGS="${EXTRA_CXXFLAGS}" \
  EXTRA_INC_FLAGS="${EXTRA_INC_FLAGS}" \
  EXTRA_LDFLAGS="${EXTRA_LDFLAGS}"
cp -f "${ROOT_DIR}/vcomm_pool/build/libvcomm_pool.so" "${ROOT_DIR}/python/vcomm/lib/libvcomm_pool.so"
record_component pyhook "${PYHOOK_HASH}"
fi

echo "=== [4/4] Building VComm Benchmark Suite ==="
make -C "${ROOT_DIR}/benchmarks" -j 4 all \
  CUDA_HOME="${CUDA_HOME}" \
  NCCL_HOME="${ROOT_DIR}/vcomm_nccl/build" \
  CXX="${CXX}" \
  GPU_ARCH="${GPU_ARCH}" \
  EXTRA_CXXFLAGS="${EXTRA_CXXFLAGS}" \
  EXTRA_NVCCFLAGS="${EXTRA_NVCCFLAGS}" \
  EXTRA_INC_FLAGS="${EXTRA_INC_FLAGS}" \
  EXTRA_LDFLAGS="${EXTRA_LDFLAGS}"

echo "=== Build Complete ==="
ls -lh "${ROOT_DIR}/vcomm_pool/build/libvcomm_pool.so" \
       "${ROOT_DIR}/vcomm_nccl/build/lib/libnccl.so.2.32.7" \
       "${ROOT_DIR}/python/vcomm/lib/libvcomm_pg_hook.so" \
       "${ROOT_DIR}/python/vcomm/lib/libvcomm_symm_ep.so" \
       "${ROOT_DIR}/benchmarks/vcomm_invariant_rkey_bench" \
       "${ROOT_DIR}/benchmarks/vcomm_symm_ep_bench" \
       "${ROOT_DIR}/benchmarks/vcomm_nccl_e2e_bench" \
       "${ROOT_DIR}/benchmarks/vcomm_colocated_rl_e2e" \
       "${ROOT_DIR}/benchmarks/vcomm_hetero_ortho_bench" \
       "${ROOT_DIR}/benchmarks/vcomm_p2p_ipc_bench"
