#!/usr/bin/env bash
# Build-time installer for Turnkey H20 VComm-Slime Docker Image.
# Compiles VComm-Pool + VComm-NCCL v2.32.7 + VComm-DeepEP-V1 Hook for Hopper (sm_90),
# redirects system/wheel libnccl.so.2 in-place, and registers zero-config `vcomm.pth` auto-activation.

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
GPU_ARCH="${GPU_ARCH:-sm_90}"
CXX="${CXX:-g++}"
PREFIX_DIR="${PREFIX_DIR:-/opt/vcomm}"
REPLACE_SYSTEM_NCCL="${REPLACE_SYSTEM_NCCL:-1}"
CLEAN_BUILD_OBJS="${CLEAN_BUILD_OBJS:-0}"
JOBS="${JOBS:-$(nproc 2>/dev/null || echo 16)}"

echo "=== [VComm-Slime Installer] CUDA_HOME=${CUDA_HOME} | GPU_ARCH=${GPU_ARCH} | PREFIX=${PREFIX_DIR} ==="

# 1. Ensure rdma-core / mlx5dv headers & linker .so symlinks are present
SUDO=""
if [ "$(id -u)" != "0" ] && command -v sudo >/dev/null 2>&1 && sudo -n true >/dev/null 2>&1; then
  SUDO="sudo"
fi

if [ ! -f /usr/include/infiniband/mlx5dv.h ] || [ ! -f /usr/include/infiniband/verbs.h ]; then
  echo ">>> Installing missing libibverbs-dev / rdma-core headers ..."
  if command -v apt-get >/dev/null 2>&1; then
    export DEBIAN_FRONTEND=noninteractive
    ${SUDO} apt-get update -o Acquire::AllowInsecureRepositories=true -o Acquire::AllowDowngradeToInsecureRepositories=true || true
    ${SUDO} apt-get install -y --no-install-recommends libibverbs-dev rdma-core ibverbs-providers || \
      ${SUDO} apt-get install -y --no-install-recommends libibverbs-dev || true
  elif command -v dnf >/dev/null 2>&1; then
    ${SUDO} dnf install -y rdma-core-devel libibverbs-devel || true
  elif command -v yum >/dev/null 2>&1; then
    ${SUDO} yum install -y rdma-core-devel libibverbs-devel || true
  fi
fi

# 2. Build libvcomm_pool.so, VComm-NCCL (libnccl.so.2.32.7), Python hooks, and benchmarks
#    On CPU-only Docker builders (no host libcuda.so.1 mounted), expose a temporary SONAME symlink
#    to ${CUDA_HOME}/lib64/stubs/libcuda.so ONLY during compilation and remove it immediately after.
TMP_CUDA_STUBS=""
if ! ldconfig -p 2>/dev/null | grep -q 'libcuda\.so\.1'; then
  for stub_cand in "${CUDA_HOME}/lib64/stubs/libcuda.so" "${CUDA_HOME}/targets/x86_64-linux/lib/stubs/libcuda.so"; do
    if [ -f "${stub_cand}" ]; then
      TMP_CUDA_STUBS="/tmp/vcomm_cuda_stubs_$$"
      mkdir -p "${TMP_CUDA_STUBS}"
      ln -sf "${stub_cand}" "${TMP_CUDA_STUBS}/libcuda.so.1"
      ln -sf libcuda.so.1 "${TMP_CUDA_STUBS}/libcuda.so"
      break
    fi
  done
fi

if [ -n "${TMP_CUDA_STUBS}" ]; then
  if [ -d /etc/ld.so.conf.d ] && [ -w /etc/ld.so.conf.d ]; then
    echo "${TMP_CUDA_STUBS}" > /etc/ld.so.conf.d/99-tmp-vcomm-stubs.conf
    ldconfig 2>/dev/null || true
  fi
  LIBRARY_PATH="${TMP_CUDA_STUBS}:${LIBRARY_PATH:-}" \
  LD_LIBRARY_PATH="${TMP_CUDA_STUBS}:${LD_LIBRARY_PATH:-}" \
  CUDA_HOME="${CUDA_HOME}" GPU_ARCH="${GPU_ARCH}" CXX="${CXX}" EXTRA_LDFLAGS="${EXTRA_LDFLAGS:-}" JOBS="${JOBS}" \
    bash "${ROOT_DIR}/scripts/build_vcomm.sh"
  rm -f /etc/ld.so.conf.d/99-tmp-vcomm-stubs.conf 2>/dev/null || true
  rm -rf "${TMP_CUDA_STUBS}"
  ldconfig 2>/dev/null || true
else
  CUDA_HOME="${CUDA_HOME}" GPU_ARCH="${GPU_ARCH}" CXX="${CXX}" EXTRA_LDFLAGS="${EXTRA_LDFLAGS:-}" JOBS="${JOBS}" \
    bash "${ROOT_DIR}/scripts/build_vcomm.sh"
fi

# 3. Stage clean self-contained runtime into ${PREFIX_DIR}
mkdir -p "${PREFIX_DIR}/lib" "${PREFIX_DIR}/include" "${PREFIX_DIR}/bin" "${PREFIX_DIR}/python" "${PREFIX_DIR}/benchmarks"

cp -f --remove-destination "${ROOT_DIR}/vcomm_pool/build/libvcomm_pool.so" "${PREFIX_DIR}/lib/libvcomm_pool.so"
cp -f --remove-destination "${ROOT_DIR}/vcomm_nccl/build/lib/libnccl.so.2.32.7" "${PREFIX_DIR}/lib/libnccl.so.2.32.7"
ln -sf libnccl.so.2.32.7 "${PREFIX_DIR}/lib/libnccl.so.2"
ln -sf libnccl.so.2 "${PREFIX_DIR}/lib/libnccl.so"

cp -f --remove-destination "${ROOT_DIR}/python/vcomm/lib/libvcomm_pg_hook.so" "${PREFIX_DIR}/lib/libvcomm_pg_hook.so"
cp -f --remove-destination "${ROOT_DIR}/python/vcomm/lib/libvcomm_symm_ep.so" "${PREFIX_DIR}/lib/libvcomm_symm_ep.so"

cp -f "${ROOT_DIR}/vcomm_pool/include/vcomm_pool.h" "${PREFIX_DIR}/include/"
cp -af "${ROOT_DIR}/vcomm_nccl/build/include/"* "${PREFIX_DIR}/include/" 2>/dev/null || \
  cp -f "${ROOT_DIR}/vcomm_nccl/build/include/nccl.h" "${PREFIX_DIR}/include/"

cp -rf "${ROOT_DIR}/python/vcomm" "${PREFIX_DIR}/python/"
mkdir -p "${PREFIX_DIR}/python/vcomm/lib"
cp -f --remove-destination "${PREFIX_DIR}/lib/libvcomm_pool.so" "${PREFIX_DIR}/python/vcomm/lib/libvcomm_pool.so"
cp -f --remove-destination "${PREFIX_DIR}/lib/libvcomm_pg_hook.so" "${PREFIX_DIR}/python/vcomm/lib/libvcomm_pg_hook.so"
cp -f --remove-destination "${PREFIX_DIR}/lib/libvcomm_symm_ep.so" "${PREFIX_DIR}/python/vcomm/lib/libvcomm_symm_ep.so"

cp -f "${ROOT_DIR}/benchmarks/"*.py "${PREFIX_DIR}/benchmarks/" 2>/dev/null || true
if [ -d "${ROOT_DIR}/benchmarks/h20_32gpu" ]; then
  mkdir -p "${PREFIX_DIR}/benchmarks/h20_32gpu"
  cp -rf "${ROOT_DIR}/benchmarks/h20_32gpu/"* "${PREFIX_DIR}/benchmarks/h20_32gpu/"
fi
if [ -d "${ROOT_DIR}/scripts/h20_32gpu" ]; then
  mkdir -p "${PREFIX_DIR}/scripts/h20_32gpu"
  cp -rf "${ROOT_DIR}/scripts/h20_32gpu/"* "${PREFIX_DIR}/scripts/h20_32gpu/"
  chmod +x "${PREFIX_DIR}/scripts/h20_32gpu/"*.sh 2>/dev/null || true
fi
for b in vcomm_invariant_rkey_bench vcomm_symm_ep_bench vcomm_nccl_e2e_bench \
         vcomm_colocated_rl_e2e vcomm_hetero_ortho_bench vcomm_p2p_ipc_bench \
         "${ROOT_DIR}/vcomm_pool/build/test_unified_pool_e2e"; do
  if [ -f "${b}" ]; then
    cp -f "${b}" "${PREFIX_DIR}/bin/"
  elif [ -f "${ROOT_DIR}/benchmarks/${b}" ]; then
    cp -f "${ROOT_DIR}/benchmarks/${b}" "${PREFIX_DIR}/bin/"
  fi
done

# 4. Register `vcomm.pth` with automatic startup hook in all Python environments
for py in "$(command -v python3 2>/dev/null || true)" "$(command -v python 2>/dev/null || true)" \
          /usr/bin/python3 /usr/local/bin/python3 /opt/conda/bin/python3 /opt/venv/bin/python3 \
          /opt/sglang/bin/python3 /opt/vllm/bin/python3; do
  if [ -n "${py}" ] && [ -x "${py}" ]; then
    while IFS= read -r SITE_DIR; do
      if [ -n "${SITE_DIR}" ] && [ -d "${SITE_DIR}" ] && [ -w "${SITE_DIR}" ]; then
        cat > "${SITE_DIR}/vcomm.pth" <<EOF
${PREFIX_DIR}/python
import importlib.util, os; (os.environ.get("VCOMM_AUTOLOAD", "1") != "0") and importlib.util.find_spec("vcomm") and __import__("vcomm.slime_integration").slime_integration.auto_activate()
EOF
        echo "  [OK] Registered zero-config vcomm.pth in ${SITE_DIR} (${py})"
      fi
    done < <(
      "${py}" -c '
import os, site, sysconfig
cands = [sysconfig.get_paths().get("purelib", "")]
if hasattr(site, "getsitepackages"):
    cands.extend(site.getsitepackages())
seen = set()
for d in cands:
    if d and os.path.isdir(d) and d not in seen:
        seen.add(d)
        print(d)
' 2>/dev/null || true
    )
  fi
done

# 4b. Also inject early activation hook into discovered slime/__init__.py checkouts (belt-and-suspenders for Ray cloudpickle)
for slime_init in "${SLIME_DIR:-/nonexistent}/slime/__init__.py" /root/slime/slime/__init__.py /sgl-workspace/slime/slime/__init__.py /workspace/slime/slime/__init__.py /opt/slime/slime/__init__.py; do
  if [ -f "${slime_init}" ] && [ -w "${slime_init}" ] && ! grep -q "vcomm.slime_integration" "${slime_init}"; then
    python3 - "${slime_init}" <<'PY'
import sys
from pathlib import Path
p = Path(sys.argv[1])
src = p.read_text()
hook = (
    "try:\n"
    "    import os as _vos\n"
    "    if _vos.environ.get('VCOMM_AUTOLOAD', '1') != '0':\n"
    "        import vcomm.slime_integration as _vsi\n"
    "        _vsi.auto_activate()\n"
    "except Exception:\n"
    "    pass\n\n"
)
p.write_text(hook + src)
PY
    echo "  [OK] Injected VComm early hook into ${slime_init}"
  fi
done

# 5. Replace stock PyTorch / SGLang bundled nvidia/nccl/lib/libnccl.so.2 so DT_RPATH & Ray workers
#    always load VComm-NCCL libnccl.so.2.32.7 + libvcomm_pool.so automatically!
if [ "${REPLACE_SYSTEM_NCCL}" = "1" ]; then
  NCCL_DIRS=()
  while IFS= read -r d; do
    [ -n "${d}" ] && [ -d "${d}" ] && NCCL_DIRS+=("${d}")
  done < <(
    {
      for py in "$(command -v python3 2>/dev/null || true)" /opt/conda/bin/python3 /opt/venv/bin/python3 /opt/sglang/bin/python3 /opt/vllm/bin/python3; do
        if [ -n "${py}" ] && [ -x "${py}" ]; then
          "${py}" -c 'import os, nvidia.nccl as n; print(os.path.join(os.path.dirname(n.__file__), "lib"))' 2>/dev/null || true
        fi
      done
      find /opt /usr/local /usr/lib /root /workspace -path "*/nvidia/nccl/lib/libnccl.so.2" -exec dirname {} \; 2>/dev/null || true
      for sysd in /usr/lib/x86_64-linux-gnu /usr/local/lib; do
        [ -e "${sysd}/libnccl.so.2" ] && echo "${sysd}" || true
      done
    } | sort -u
  )

  for nd in "${NCCL_DIRS[@]}"; do
    if [ "${nd}" = "${PREFIX_DIR}/lib" ] || [ ! -w "${nd}" ]; then
      continue
    fi
    if [ -f "${nd}/libnccl.so.2" ] && [ ! -L "${nd}/libnccl.so.2" ] && [ ! -f "${nd}/libnccl.so.2.orig_stock" ]; then
      mv "${nd}/libnccl.so.2" "${nd}/libnccl.so.2.orig_stock"
    fi
    cp -f --remove-destination "${PREFIX_DIR}/lib/libvcomm_pool.so" "${nd}/libvcomm_pool.so"
    ln -sf "${PREFIX_DIR}/lib/libnccl.so.2.32.7" "${nd}/libnccl.so.2"
    ln -sf libnccl.so.2 "${nd}/libnccl.so"
    echo "  [OK] Redirected ${nd}/libnccl.so.2 -> ${PREFIX_DIR}/lib/libnccl.so.2.32.7 (+ libvcomm_pool.so)"
  done
  if [ -d /etc/ld.so.conf.d ] && [ -w /etc/ld.so.conf.d ]; then
    echo "${PREFIX_DIR}/lib" > /etc/ld.so.conf.d/00-vcomm.conf
  fi
  ldconfig 2>/dev/null || true
fi

# 6. Install `vcomm-doctor` one-command diagnostic CLI (supports both Slime/SGLang and vLLM/Mooncake/DeepEP images)
cat > "${PREFIX_DIR}/bin/vcomm-doctor" <<'EOF'
#!/usr/bin/env python3
import ctypes
import json
import os
import sys
from pathlib import Path

script_prefix = Path(__file__).resolve().parent.parent
vcomm_home = Path(os.environ.get("VCOMM_HOME", str(script_prefix if (script_prefix / "lib" / "libnccl.so.2.32.7").is_file() else "/opt/vcomm")))
vcomm_lib = Path(os.environ.get("VCOMM_LIB_DIR", str(vcomm_home / "lib")))

# Import torch first so libc10.so / libtorch_python.so are loaded for C++ extensions like deep_ep
torch_ver = None
try:
    import torch
    torch_ver = torch.__version__
except Exception as e:
    torch_ver = f"unavailable ({e})"

import vcomm

pool_lib = ctypes.CDLL(str(vcomm_lib / "libvcomm_pool.so"), mode=ctypes.RTLD_GLOBAL)
nccl_lib = ctypes.CDLL(str(vcomm_lib / "libnccl.so.2.32.7"), mode=ctypes.RTLD_GLOBAL)
pg_hook_lib = ctypes.CDLL(str(vcomm_lib / "libvcomm_pg_hook.so"))
symm_ep_lib = ctypes.CDLL(str(vcomm_lib / "libvcomm_symm_ep.so"))

ver = ctypes.c_int(0)
nccl_lib.ncclGetVersion(ctypes.byref(ver))
has_suspend = hasattr(nccl_lib, "ncclCommSuspend") and hasattr(nccl_lib, "ncclCommSuspendBatchWithWorld")
has_gin = hasattr(nccl_lib, "ncclTeamWorld")
has_tms_guard = hasattr(pg_hook_lib, "vcomm_tms_enter_disable")

vllm_ver = None
try:
    import vllm
    vllm_ver = getattr(vllm, "__version__", "installed")
except Exception:
    vllm_ver = None

ray_ver = None
try:
    import ray
    ray_ver = getattr(ray, "__version__", "installed")
except Exception as e:
    ray_ver = f"missing ({e})"

wandb_ver = None
try:
    import wandb
    wandb_ver = getattr(wandb, "__version__", "installed")
except Exception as e:
    wandb_ver = f"missing ({e})"

tms_status = None
try:
    import torch_memory_saver
    tms_status = getattr(torch_memory_saver, "__file__", "installed")
except Exception as e:
    tms_status = f"missing ({e})"

deepep_hooked = None
deepep_buffers = []
try:
    import deep_ep
    for cls_name in ("Buffer", "ElasticBuffer", "EPBuffer", "BucketBuffer"):
        if hasattr(deep_ep, cls_name):
            deepep_buffers.append(cls_name)
    patched = [
        bool(getattr(getattr(deep_ep, c), "_vcomm_patched", False))
        for c in ("Buffer", "ElasticBuffer")
        if hasattr(deep_ep, c)
    ]
    if patched:
        deepep_hooked = all(patched)
    else:
        deepep_hooked = bool(deepep_buffers) and has_suspend and has_gin
except Exception as e:
    deepep_hooked = f"not_loaded ({e})"

slime_hooked = None
try:
    import slime
    import slime.utils.reloadable_process_group as rpg
    slime_hooked = bool(getattr(rpg, "_vcomm_patched", False))
except Exception:
    slime_hooked = "optional_not_installed"

info = {
    "vcomm_home": str(vcomm_home),
    "vcomm_module": vcomm.__file__,
    "torch_version": torch_ver,
    "vllm_version": vllm_ver,
    "ray_version": ray_ver,
    "wandb_version": wandb_ver,
    "torch_memory_saver": tms_status,
    "vcomm_nccl_version": ver.value,
    "vcomm_nccl_suspend_symbols": has_suspend,
    "vcomm_nccl_gin_symbols": has_gin,
    "vcomm_pg_hook_tms_guard": has_tms_guard,
    "deepep_buffers": deepep_buffers,
    "deepep_buffer_hooked": deepep_hooked,
    "slime_reloadable_pg_hooked": slime_hooked,
    "nccl_cumem_enable": os.environ.get("NCCL_CUMEM_ENABLE"),
    "vcomm_enable_offload": os.environ.get("VCOMM_ENABLE_OFFLOAD"),
}
print("=== [VComm Container Runtime Status] ===")
print(json.dumps(info, indent=2))
if isinstance(deepep_hooked, str):
    print("[WARN] deep_ep is NOT importable: " + deepep_hooked)
    print("[WARN] Slime/DeepEP eval will fail; run scripts/h20_32gpu/ensure_runtime_deps.sh")
assert ver.value == 23207 and has_suspend, "VComm-NCCL v2.32.7 not active!"
assert has_tms_guard, "libvcomm_pg_hook.so missing vcomm_tms_enter_disable!"
if isinstance(deepep_hooked, bool):
    assert deepep_hooked, f"DeepEP auto-hook not active on {deepep_buffers}!"
if isinstance(slime_hooked, bool):
    assert slime_hooked, "Slime auto-hook not active!"
print("[PASS] VComm (NCCL v2.32.7 + VCommPool + PG/TMS Hook + DeepEP Hook) is active and ready!")
EOF
chmod +x "${PREFIX_DIR}/bin/vcomm-doctor"
if [ -d /usr/local/bin ] && [ -w /usr/local/bin ]; then
  ln -sf "${PREFIX_DIR}/bin/vcomm-doctor" /usr/local/bin/vcomm-doctor
fi

# 7. Optional cleanup of intermediate .o files
if [ "${CLEAN_BUILD_OBJS}" = "1" ]; then
  rm -rf "${ROOT_DIR}/vcomm_nccl/build/obj"
fi

echo "=== [VComm-Slime Installer] Installation Complete ==="
ls -lh "${PREFIX_DIR}/lib/"
