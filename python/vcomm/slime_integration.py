"""Zero-Code-Change THUDM/slime + SGLang + Megatron-Core VComm Integration.

Automatically virtualizes and reclaims 100% of:
  1. NCCL communicators across BOTH Megatron Train Actors (`WORLD`, `TP`, `PP`, `DP`, `CP`, `EP`, `ETP`)
     AND SGLang Rollout Engines (`tp_group`, `dp_group`, `pp_group`, `moe_ep_group`):
       - Cross-node GPUDirect RDMA channel buffers (SuperSlab + Umbrella Indirect MKey)
       - Intra-node NVLink P2P shared buffers (4 GiB mirror IPC SuperSlab + 4 KiB header backup)
       - Hopper/Blackwell NVLS multicast UC/MC segments (`cuMulticastUnbind` / `BindMem`)
       - PXN proxy buffers & compacted local control-plane structs (`devComm`, `devPeers`, etc.)
  2. DeepEP V1 (`deep_ep.Buffer`) across BOTH Megatron (`DeepEPManager`) AND SGLang (`DeepEPBuffer`):
       - Intra-node NVLink CUDA IPC buffers (`num_nvl_bytes` + 160 B trailer via UDS `SCM_RIGHTS`)
       - Local 32 MiB `workspace` VMM buffer
       - Cross-node NVSHMEM IBGDA symmetric GPU heap (`num_rdma_bytes` + full unused heap tail via
         ConnectX-7 VA-Based Indirect MKey, 0 B RKey re-exchange, Cycle-1 stale FD cleanup)

Activated automatically at Python startup via `vcomm_autoload.pth` inside the VComm-Slime Docker image
whenever `VCOMM_ENABLE_OFFLOAD=1` (default). Set `VCOMM_ENABLE_OFFLOAD=0` for stock Slime ablation.
"""

from __future__ import annotations

import builtins
import logging
import os
import sys
from functools import wraps
from pathlib import Path
from typing import Any, Dict, MutableMapping, Optional

from .deepep_hook import enable_deepep_hook
from .nccl_hook import exclude_new_comms_scope
from .rl_lifecycle import VCommColocatedManager

logger = logging.getLogger(__name__)

_PROCESS_VCOMM_MGR: Optional[VCommColocatedManager] = None
_AUTO_ACTIVATED = False
_IN_SLIME_WEIGHT_UPDATE_DEPTH = 0


def _discover_cuda_runtime_lib_dirs() -> list[str]:
    dirs: list[str] = []
    for cand in (
        os.environ.get("CUDA_HOME", ""),
        "/usr/local/cuda",
        "/usr/local/cuda-12.9",
        "/usr/local/cuda-12.8",
        "/tmp/nccl_rdma_test/cuda128",
    ):
        if not cand:
            continue
        for sub in ("lib64", "targets/x86_64-linux/lib"):
            p = Path(cand) / sub
            if p.is_dir() and str(p) not in dirs:
                dirs.append(str(p))
    for sp in list(sys.path):
        if not sp:
            continue
        p = Path(sp) / "nvidia" / "cuda_runtime" / "lib"
        if p.is_dir() and str(p) not in dirs:
            dirs.append(str(p))
    return dirs


def _sync_expandable_segments_alloc_conf(env: MutableMapping[str, str]) -> None:
    if (env.get("SLIME_ENABLE_EXPANDABLE_SEGMENTS") or os.environ.get("SLIME_ENABLE_EXPANDABLE_SEGMENTS", "0")) != "1":
        return
    cur_conf = env.get("PYTORCH_CUDA_ALLOC_CONF") or os.environ.get("PYTORCH_CUDA_ALLOC_CONF", "")
    if "expandable_segments" not in cur_conf.lower():
        env["PYTORCH_CUDA_ALLOC_CONF"] = f"{cur_conf},expandable_segments:True" if cur_conf else "expandable_segments:True"


def is_vcomm_enabled() -> bool:
    return os.environ.get("VCOMM_ENABLE_OFFLOAD", "1").strip().lower() not in {"0", "false", "no", "off"}


def is_train_vcomm_enabled() -> bool:
    return is_vcomm_enabled() and os.environ.get("VCOMM_ENABLE_TRAIN_OFFLOAD", "1").strip().lower() not in {
        "0",
        "false",
        "no",
        "off",
    }


def is_rollout_vcomm_enabled() -> bool:
    return is_vcomm_enabled() and os.environ.get("VCOMM_ENABLE_ROLLOUT_OFFLOAD", "1").strip().lower() not in {
        "0",
        "false",
        "no",
        "off",
    }


def get_process_vcomm_manager() -> VCommColocatedManager:
    global _PROCESS_VCOMM_MGR
    if _PROCESS_VCOMM_MGR is None:
        _PROCESS_VCOMM_MGR = VCommColocatedManager(use_world_barrier=True, auto_hook_deepep=True)
    return _PROCESS_VCOMM_MGR


def build_chained_ld_preload(existing_preload: str = "", vcomm_lib_dir: Optional[str] = None) -> str:
    """Keep `torch_memory_saver` and system/RDMA preload shims BEFORE `libvcomm_pg_hook.so` and `libnccl.so.2.32.7`.

    IMPORTANT: `libvcomm_pg_hook.so` interposes `dlsym()`. Any external preload shim (such as Tencent H20's
    `/opt/rdma-fork-fix/fix_fork_unneeded.so`) that calls `dlsym(RTLD_NEXT, ...)` MUST appear BEFORE
    `libvcomm_pg_hook.so` in `LD_PRELOAD`; otherwise `rdlsym(RTLD_NEXT, ...)` invoked from `libvcomm_pg_hook.so`
    searches after `libvcomm_pg_hook.so` and resolves back to the shim itself, causing infinite recursion / SIGSEGV!
    """
    pkg_dir = Path(__file__).resolve().parent
    lib_dir = Path(vcomm_lib_dir or os.environ.get("VCOMM_LIB_DIR", "/opt/vcomm/lib"))
    hook_cands = [
        os.environ.get("VCOMM_PG_HOOK_LIB", ""),
        str(lib_dir / "libvcomm_pg_hook.so"),
        str(pkg_dir / "lib" / "libvcomm_pg_hook.so"),
    ]
    nccl_cands = [
        os.environ.get("VCOMM_NCCL_LIB", ""),
        str(lib_dir / "libnccl.so.2.32.7"),
    ]
    hook_so = next((p for p in hook_cands if p and Path(p).is_file()), "")
    nccl_so = next((p for p in nccl_cands if p and Path(p).is_file()), "")

    is_cuda12 = False
    if "torch" in sys.modules:
        t_cuda = str(getattr(getattr(sys.modules["torch"], "version", None), "cuda", "") or "")
        if t_cuda.startswith("12."):
            is_cuda12 = True
    if not is_cuda12:
        for cdir in _discover_cuda_runtime_lib_dirs():
            if any(Path(cdir).glob("libcudart.so.12*")) and not any(Path(cdir).glob("libcudart.so.13*")):
                is_cuda12 = True
                break

    tms_items = []
    other_items = []
    for raw in existing_preload.split(":"):
        item = raw.strip()
        if not item:
            continue
        if "torch_memory_saver" in item:
            # Upstream THUDM/slime checks `_cu13.abi3.so` before `_cu12.abi3.so`;
            # torch_memory_saver >= 0.0.10 ships BOTH in the same wheel.
            if is_cuda12 and "_cu13." in item:
                cu12_cand = item.replace("_cu13.", "_cu12.")
                if Path(cu12_cand).is_file():
                    item = cu12_cand
            if item not in tms_items:
                tms_items.append(item)
        elif item not in (hook_so, nccl_so) and "libvcomm_pg_hook.so" not in item and "libnccl.so" not in item:
            if item not in other_items:
                other_items.append(item)

    vcomm_items = [p for p in (hook_so, nccl_so) if p]
    ordered = tms_items + other_items + vcomm_items
    return ":".join(ordered)


def ensure_vcomm_runtime_env(env: MutableMapping[str, str], vcomm_lib_dir: Optional[str] = None) -> None:
    if not is_vcomm_enabled():
        return
    lib_dir = vcomm_lib_dir or os.environ.get("VCOMM_LIB_DIR", "/opt/vcomm/lib")
    vcomm_home = os.environ.get("VCOMM_HOME") or str(Path(lib_dir).parent)
    cur_preload = env.get("LD_PRELOAD") or os.environ.get("LD_PRELOAD", "")
    chained = build_chained_ld_preload(cur_preload, vcomm_lib_dir=lib_dir)
    if chained:
        env["LD_PRELOAD"] = chained

    ld_front: list[str] = []
    if Path(lib_dir).is_dir():
        ld_front.append(lib_dir)
    for cdir in _discover_cuda_runtime_lib_dirs():
        if cdir not in ld_front:
            ld_front.append(cdir)
    cur_ld = env.get("LD_LIBRARY_PATH") or os.environ.get("LD_LIBRARY_PATH", "")
    for p in cur_ld.split(":"):
        if p and p not in ld_front:
            ld_front.append(p)
    if ld_front:
        env["LD_LIBRARY_PATH"] = ":".join(ld_front)

    env["NCCL_CUMEM_ENABLE"] = "1"
    env.setdefault("EP_SUPPRESS_NCCL_CHECK", "1")
    if (Path(vcomm_home) / "include" / "nccl.h").is_file() and (Path(lib_dir) / "libnccl.so.2.32.7").is_file():
        env.setdefault("EP_NCCL_ROOT_DIR", vcomm_home)
    if "NVCC_PREPEND_FLAGS" in os.environ and os.environ["NVCC_PREPEND_FLAGS"]:
        env.setdefault("NVCC_PREPEND_FLAGS", os.environ["NVCC_PREPEND_FLAGS"])
    env.setdefault("NCCL_NET_GDR_LEVEL", "SYS")
    env.setdefault("VCOMM_ENABLE_OFFLOAD", "1")
    env.setdefault("VCOMM_POOL_ENABLE_OFFLOAD", "1")
    env.setdefault("VCOMM_POOL_OPT_CTRL_COMPACT", "1")
    env.setdefault("VCOMM_POOL_STATEFUL_RESIDENT_MB", "0")
    env.setdefault("VCOMM_POOL_OPT_SUPERSLAB", "1")
    env.setdefault("VCOMM_POOL_OPT_UMBRELLA", "1")
    env.setdefault("VCOMM_POOL_OPT_BATCH", "1")
    env.setdefault("SLIME_DESTROY_WORLD_PROCESS_GROUP", "0")
    _sync_expandable_segments_alloc_conf(env)


_LAST_COMM_LIFECYCLE: Dict[str, Optional[Dict[str, Any]]] = {"suspend": None, "resume": None}


def get_last_comm_lifecycle() -> Dict[str, Optional[Dict[str, Any]]]:
    """Breakdown of the most recent VComm NCCL+DeepEP suspend/resume issued via slime's
    `destroy_process_groups()` / `reload_process_groups()` (for benchmark instrumentation)."""
    return dict(_LAST_COMM_LIFECYCLE)


def vcomm_slime_comm_suspend(role_label: str = "actor") -> Dict[str, Any]:
    mgr = get_process_vcomm_manager()
    res = mgr.offload_actor(empty_cache=False)
    _LAST_COMM_LIFECYCLE["suspend"] = res
    rank_str = os.environ.get("RANK", "0")
    if rank_str == "0" or os.environ.get("VCOMM_VERBOSE_LOG", "0") == "1":
        print(
            f"[VComm-Slime {role_label}] Offloaded NCCL+DeepEP: "
            f"reclaimed={res['hbm_reclaimed_mb']:.1f} MB | "
            f"nccl={res['nccl_ms']:.2f} ms + ep={res['ep_ms']:.2f} ms",
            flush=True,
        )
    return res


def vcomm_slime_comm_resume(role_label: str = "actor", skip_deepep: bool = False) -> Dict[str, Any]:
    mgr = get_process_vcomm_manager()
    res = mgr.onload_actor(skip_deepep=skip_deepep)
    _LAST_COMM_LIFECYCLE["resume"] = res
    rank_str = os.environ.get("RANK", "0")
    if rank_str == "0" or os.environ.get("VCOMM_VERBOSE_LOG", "0") == "1":
        print(
            f"[VComm-Slime {role_label}] Onloaded NCCL+DeepEP: "
            f"nccl={res['nccl_ms']:.2f} ms + ep={res['ep_ms']:.2f} ms "
            f"(rkey_invariant={res['all_rkeys_invariant']}, va_invariant={res['all_vas_invariant']})",
            flush=True,
        )
    return res


def _patch_slime_reloadable_pg(mod: Any) -> None:
    if getattr(mod, "_vcomm_patched", False) or not is_vcomm_enabled():
        return
    if not (callable(getattr(mod, "destroy_process_groups", None)) and callable(getattr(mod, "reload_process_groups", None))):
        return

    orig_mp = getattr(mod, "monkey_patch_torch_dist", None)
    orig_reg = getattr(mod, "register_default_process_group", None)
    orig_destroy = getattr(mod, "destroy_process_groups", None)
    orig_reload = getattr(mod, "reload_process_groups", None)

    def _vcomm_monkey_patch_torch_dist() -> None:
        enable_deepep_hook()

    def _vcomm_register_default_pg(*args: Any, **kwargs: Any) -> None:
        enable_deepep_hook()

    def _vcomm_destroy_pgs() -> None:
        if is_train_vcomm_enabled():
            vcomm_slime_comm_suspend(role_label="megatron-actor")

    def _vcomm_reload_pgs() -> None:
        if is_train_vcomm_enabled():
            vcomm_slime_comm_resume(
                role_label="megatron-actor",
                skip_deepep=(_IN_SLIME_WEIGHT_UPDATE_DEPTH > 0),
            )

    mod.monkey_patch_torch_dist = _vcomm_monkey_patch_torch_dist
    mod.register_default_process_group = _vcomm_register_default_pg
    mod.destroy_process_groups = _vcomm_destroy_pgs
    mod.reload_process_groups = _vcomm_reload_pgs
    if hasattr(mod, "ReloadableProcessGroup"):
        mod.ReloadableProcessGroup.destroy_process_groups = staticmethod(_vcomm_destroy_pgs)
        mod.ReloadableProcessGroup.reload_process_groups = staticmethod(_vcomm_reload_pgs)

    # Rebind any already-imported function references across all loaded modules (including __main__ / actor)
    rebind_map = {}
    if orig_mp is not None:
        rebind_map[id(orig_mp)] = _vcomm_monkey_patch_torch_dist
    if orig_reg is not None:
        rebind_map[id(orig_reg)] = _vcomm_register_default_pg
    if orig_destroy is not None:
        rebind_map[id(orig_destroy)] = _vcomm_destroy_pgs
    if orig_reload is not None:
        rebind_map[id(orig_reload)] = _vcomm_reload_pgs

    if rebind_map:
        for loaded_mod in list(sys.modules.values()):
            if loaded_mod is None or loaded_mod is mod:
                continue
            try:
                mod_dict = vars(loaded_mod)
            except TypeError:
                continue
            for attr_k, attr_v in list(mod_dict.items()):
                repl = rebind_map.get(id(attr_v))
                if repl is not None:
                    try:
                        setattr(loaded_mod, attr_k, repl)
                    except Exception:
                        pass

    mod._vcomm_patched = True


def _patch_slime_actor_module(mod: Any) -> None:
    if getattr(mod, "_vcomm_patched", False) or not is_vcomm_enabled():
        return
    cls = getattr(mod, "MegatronTrainRayActor", None)
    if cls is None:
        return
    rpg = sys.modules.get("slime.utils.reloadable_process_group")
    if rpg is not None and getattr(rpg, "_vcomm_patched", False):
        mod.monkey_patch_torch_dist = rpg.monkey_patch_torch_dist
        mod.register_default_process_group = rpg.register_default_process_group
        mod.destroy_process_groups = rpg.destroy_process_groups
        mod.reload_process_groups = rpg.reload_process_groups

        orig_uw = getattr(cls, "update_weights", None)
        if callable(orig_uw) and not getattr(orig_uw, "_vcomm_wrapped_uw", False):

            @wraps(orig_uw)
            def _wrapped_actor_uw(self: Any, *args: Any, **kwargs: Any) -> Any:
                global _IN_SLIME_WEIGHT_UPDATE_DEPTH
                _IN_SLIME_WEIGHT_UPDATE_DEPTH += 1
                try:
                    return orig_uw(self, *args, **kwargs)
                finally:
                    _IN_SLIME_WEIGHT_UPDATE_DEPTH = max(0, _IN_SLIME_WEIGHT_UPDATE_DEPTH - 1)

            _wrapped_actor_uw._vcomm_wrapped_uw = True  # type: ignore[attr-defined]
            cls.update_weights = _wrapped_actor_uw
        mod._vcomm_patched = True


def _patch_slime_ray_env_module(mod: Any) -> None:
    if getattr(mod, "_vcomm_patched_env", False) or not is_vcomm_enabled():
        return
    orig_add_env = getattr(mod, "add_default_ray_env_vars", None)
    if not callable(orig_add_env):
        return

    @wraps(orig_add_env)
    def _wrapped_add_env(env_vars: Optional[Dict[str, str]] = None) -> Dict[str, str]:
        out = dict(orig_add_env(env_vars))
        ensure_vcomm_runtime_env(out)
        return out

    mod.add_default_ray_env_vars = _wrapped_add_env
    mod._vcomm_patched_env = True
    mod._vcomm_patched = True


def _patch_slime_actor_group(mod: Any) -> None:
    _patch_slime_ray_env_module(mod)


def _patch_slime_sglang_runtime(mod: Any) -> None:
    if getattr(mod, "_vcomm_patched", False) or not is_vcomm_enabled():
        return
    orig_prep = getattr(mod, "prepare_server_environment", None)
    if not callable(orig_prep):
        return

    @wraps(orig_prep)
    def _wrapped_prep(environ: MutableMapping[str, str]) -> Any:
        res = orig_prep(environ)
        ensure_vcomm_runtime_env(environ)
        return res

    mod.prepare_server_environment = _wrapped_prep
    sge = sys.modules.get("slime.backends.sglang_utils.sglang_engine")
    if sge is not None and hasattr(sge, "prepare_server_environment"):
        sge.prepare_server_environment = _wrapped_prep
    mod._vcomm_patched = True


def _wrap_fn_with_exclude_scope(fn: Any) -> Any:
    if getattr(fn, "_vcomm_excl_wrapped", False):
        return fn

    @wraps(fn)
    def _wrapped(*args: Any, **kwargs: Any) -> Any:
        with exclude_new_comms_scope():
            return fn(*args, **kwargs)

    _wrapped._vcomm_excl_wrapped = True  # type: ignore[attr-defined]
    return _wrapped


def _patch_slime_weight_sync(mod: Any) -> None:
    if getattr(mod, "_vcomm_patched", False) or not is_vcomm_enabled():
        return
    patched_any = False
    for fn_name in (
        "connect_rollout_engines_from_distributed",
        "update_weights_from_distributed",
    ):
        orig_fn = getattr(mod, fn_name, None)
        if callable(orig_fn):
            setattr(mod, fn_name, _wrap_fn_with_exclude_scope(orig_fn))
            patched_any = True

    uw_cls = getattr(mod, "UpdateWeightFromDistributed", None)
    if uw_cls is not None:
        for m_name in ("connect_rollout_engines", "update_weights"):
            orig_m = getattr(uw_cls, m_name, None)
            if callable(orig_m):
                setattr(uw_cls, m_name, _wrap_fn_with_exclude_scope(orig_m))
                patched_any = True

    if patched_any:
        mod._vcomm_patched = True


def _should_toggle_sglang_vcomm(recv_req: Any) -> bool:
    if not is_rollout_vcomm_enabled():
        return False
    tags = getattr(recv_req, "tags", None)
    if tags is None or len(tags) == 0:
        return True
    return ("weights" in tags) or ("all" in tags)


def _patch_sglang_release_resume_cls(cls: Any) -> bool:
    if cls is None or getattr(cls, "_vcomm_patched_mem", False) or not is_vcomm_enabled():
        return False
    orig_rel = getattr(cls, "release_memory_occupation", None)
    orig_res = getattr(cls, "resume_memory_occupation", None)
    if not (callable(orig_rel) and callable(orig_res)):
        return False

    @wraps(orig_rel)
    def _wrapped_release(self: Any, recv_req: Any = None, *args: Any, **kwargs: Any) -> Any:
        out = orig_rel(self, recv_req, *args, **kwargs) if recv_req is not None else orig_rel(self, *args, **kwargs)
        if _should_toggle_sglang_vcomm(recv_req):
            try:
                vcomm_slime_comm_suspend(role_label="sglang-rollout")
            except Exception as exc:
                logger.warning("[VComm-Slime] SGLang comm suspend warning: %s", exc)
        return out

    @wraps(orig_res)
    def _wrapped_resume(self: Any, recv_req: Any = None, *args: Any, **kwargs: Any) -> Any:
        if _should_toggle_sglang_vcomm(recv_req):
            try:
                vcomm_slime_comm_resume(role_label="sglang-rollout")
            except Exception as exc:
                logger.warning("[VComm-Slime] SGLang comm resume warning: %s", exc)
        return orig_res(self, recv_req, *args, **kwargs) if recv_req is not None else orig_res(self, *args, **kwargs)

    cls.release_memory_occupation = _wrapped_release
    cls.resume_memory_occupation = _wrapped_resume
    cls._vcomm_patched_mem = True
    return True


def _patch_sglang_init_weight_group_cls(cls: Any) -> bool:
    if cls is None or getattr(cls, "_vcomm_patched_wg", False) or not is_vcomm_enabled():
        return False
    patched = False
    for m_name in ("init_weights_update_group", "update_weights_from_distributed"):
        orig_m = getattr(cls, m_name, None)
        if callable(orig_m):
            setattr(cls, m_name, _wrap_fn_with_exclude_scope(orig_m))
            patched = True
    if patched:
        cls._vcomm_patched_wg = True
    return patched


def _try_patch_loaded_targets() -> None:
    m = sys.modules.get("slime.utils.reloadable_process_group")
    if m is not None:
        _patch_slime_reloadable_pg(m)

    m = sys.modules.get("slime.backends.megatron_utils.actor")
    if m is not None:
        _patch_slime_actor_module(m)

    for ray_mod_name in ("slime.ray.utils", "slime.ray.actor_group", "slime.ray.placement_group"):
        m = sys.modules.get(ray_mod_name)
        if m is not None:
            _patch_slime_ray_env_module(m)

    m = sys.modules.get("slime.backends.sglang_utils.runtime")
    if m is not None:
        _patch_slime_sglang_runtime(m)
        sge = sys.modules.get("slime.backends.sglang_utils.sglang_engine")
        if sge is not None and hasattr(m, "prepare_server_environment"):
            sge.prepare_server_environment = m.prepare_server_environment

    m = sys.modules.get("slime.backends.megatron_utils.update_weight.update_weight_from_distributed")
    if m is not None:
        _patch_slime_weight_sync(m)

    # SGLang 0.5.12 / 0.5.15 / 0.5.21+ Scheduler release/resume hooks
    for mod_name, cls_names in (
        ("sglang.srt.managers.scheduler_components.weight_updater", ("WeightUpdater",)),
        ("sglang.srt.managers.scheduler_update_weights_mixin", ("SchedulerUpdateWeightsMixin", "SchedulerWeightUpdaterManager")),
        ("sglang.srt.managers.scheduler", ("Scheduler",)),
    ):
        sm = sys.modules.get(mod_name)
        if sm is not None:
            for cn in cls_names:
                _patch_sglang_release_resume_cls(getattr(sm, cn, None))

    # SGLang 0.5.12 / 0.5.15 / 0.5.21+ ModelRunner weight-sync group exclusion
    for mod_name, cls_names in (
        ("sglang.srt.model_executor.model_runner_components.weight_updater", ("WeightUpdater",)),
        ("sglang.srt.model_executor.model_runner", ("ModelRunner",)),
    ):
        sm = sys.modules.get(mod_name)
        if sm is not None:
            for cn in cls_names:
                _patch_sglang_init_weight_group_cls(getattr(sm, cn, None))


_WATCHED_PREFIXES = ("slime.", "sglang.srt.")


class _VCommLoaderWrapper:
    def __init__(self, orig_loader: Any, fullname: str) -> None:
        self._orig = orig_loader
        self._fullname = fullname

    def __getattr__(self, name: str) -> Any:
        return getattr(self._orig, name)

    def create_module(self, spec: Any) -> Any:
        if hasattr(self._orig, "create_module"):
            return self._orig.create_module(spec)
        return None

    def exec_module(self, module: Any) -> None:
        self._orig.exec_module(module)
        _try_patch_loaded_targets()


class _VCommMetaPathFinder:
    """Intercepts C-level `_pickle.c` / `PyImport_Import` module loads before `_find_and_load` returns."""

    def __init__(self) -> None:
        self._in_find = False

    def find_spec(self, fullname: str, path: Any, target: Any = None) -> Any:
        if self._in_find:
            return None
        if not (fullname in ("slime", "sglang", "deep_ep") or fullname.startswith(_WATCHED_PREFIXES)):
            return None
        self._in_find = True
        try:
            for finder in sys.meta_path:
                if finder is self or not hasattr(finder, "find_spec"):
                    continue
                spec = finder.find_spec(fullname, path, target)
                if spec is not None and spec.loader is not None and not isinstance(spec.loader, _VCommLoaderWrapper):
                    spec.loader = _VCommLoaderWrapper(spec.loader, fullname)
                    return spec
        finally:
            self._in_find = False
        return None


def auto_activate() -> bool:
    """Zero-config entrypoint invoked automatically at Python interpreter startup via `vcomm_autoload.pth`."""
    global _AUTO_ACTIVATED
    if _AUTO_ACTIVATED:
        return True
    if not is_vcomm_enabled():
        return False

    os.environ.setdefault("NCCL_CUMEM_ENABLE", "1")
    os.environ.setdefault("EP_SUPPRESS_NCCL_CHECK", "1")
    os.environ.setdefault("SLIME_DESTROY_WORLD_PROCESS_GROUP", "0")

    pkg_dir = Path(__file__).resolve().parent
    prefix_guess = pkg_dir.parent.parent
    vcomm_home = os.environ.get("VCOMM_HOME", "")
    if not vcomm_home:
        if (prefix_guess / "lib" / "libnccl.so.2.32.7").is_file():
            vcomm_home = str(prefix_guess)
        else:
            vcomm_home = "/opt/vcomm"
    vcomm_lib_dir = Path(os.environ.get("VCOMM_LIB_DIR", str(Path(vcomm_home) / "lib")))
    if (Path(vcomm_home) / "include" / "nccl.h").is_file():
        os.environ.setdefault("EP_NCCL_ROOT_DIR", vcomm_home)
    if vcomm_lib_dir.is_dir():
        os.environ.setdefault("VCOMM_HOME", vcomm_home)
        os.environ.setdefault("VCOMM_LIB_DIR", str(vcomm_lib_dir))

    # Register VComm's `libvcomm_pool.so` + `libnccl.so.2.32.7` (SONAME `libnccl.so.2`) in
    # `RTLD_GLOBAL` BEFORE `import torch` or `import deep_ep` runs, so neither PyTorch's
    # bundled `nvidia/nccl/lib/libnccl.so.2` RPATH nor missing `LD_PRELOAD` can shadow
    # VComm-NCCL 2.32.7 (`ncclCommSuspend` + `ncclTeamWorld`).
    cur_preload = os.environ.get("LD_PRELOAD", "")
    if "libamem" not in cur_preload and os.environ.get("VCOMM_PRELOAD_NCCL_GLOBAL", "1") != "0":
        try:
            import ctypes

            for cdir in _discover_cuda_runtime_lib_dirs():
                for crt in sorted(Path(cdir).glob("libcudart.so.*"), reverse=True):
                    if crt.is_file():
                        try:
                            ctypes.CDLL(str(crt), mode=ctypes.RTLD_GLOBAL)
                            break
                        except OSError:
                            continue
                else:
                    continue
                break

            pool_cands = [
                vcomm_lib_dir / "libvcomm_pool.so",
                pkg_dir / "lib" / "libvcomm_pool.so",
            ]
            for pc in pool_cands:
                if pc.is_file():
                    ctypes.CDLL(str(pc), mode=ctypes.RTLD_GLOBAL)
                    break

            nccl_cands = [
                Path(os.environ["VCOMM_NCCL_LIB"]) if os.environ.get("VCOMM_NCCL_LIB") else None,
                vcomm_lib_dir / "libnccl.so.2.32.7",
                pkg_dir.parent.parent / "vcomm_nccl" / "build" / "lib" / "libnccl.so.2.32.7",
            ]
            for nc in nccl_cands:
                if nc is not None and nc.is_file():
                    ctypes.CDLL(str(nc), mode=ctypes.RTLD_GLOBAL)
                    break
        except Exception:
            pass

    _sync_expandable_segments_alloc_conf(os.environ)
    try:
        enable_deepep_hook()
    except Exception:
        pass

    sys.meta_path.insert(0, _VCommMetaPathFinder())
    _try_patch_loaded_targets()

    import importlib

    orig_import = builtins.__import__
    orig_import_module = importlib.import_module
    in_hook = False

    def _slime_wrapping_import(
        name: str,
        globals: Any = None,
        locals: Any = None,
        fromlist: Any = (),
        level: int = 0,
    ) -> Any:
        nonlocal in_hook
        mod = orig_import(name, globals, locals, fromlist, level)
        if not in_hook and (
            name in ("slime", "sglang", "deep_ep")
            or name.startswith(_WATCHED_PREFIXES)
            or (level > 0 and isinstance(globals, dict) and str(globals.get("__package__", "")).startswith(("slime", "sglang")))
        ):
            in_hook = True
            try:
                _try_patch_loaded_targets()
            finally:
                in_hook = False
        return mod

    def _slime_wrapping_import_module(name: str, package: Optional[str] = None) -> Any:
        nonlocal in_hook
        mod = orig_import_module(name, package)
        if not in_hook and (
            name in ("slime", "sglang", "deep_ep")
            or name.startswith(_WATCHED_PREFIXES)
            or (package and package.startswith(("slime", "sglang")))
        ):
            in_hook = True
            try:
                _try_patch_loaded_targets()
            finally:
                in_hook = False
        return mod

    builtins.__import__ = _slime_wrapping_import
    importlib.import_module = _slime_wrapping_import_module
    _AUTO_ACTIVATED = True
    return True


def patch_slime_for_vcomm() -> bool:
    return auto_activate()
