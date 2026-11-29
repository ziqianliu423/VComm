"""Colocated RL Lifecycle Controller for veRL and slime (offload_actor / onload_actor)."""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, MutableMapping, Optional, Sequence

from .deepep_hook import (
    VCommDeepEPBuffer,
    VCommLiveDeepEPAdapter,
    enable_deepep_hook,
    get_live_deepep_adapters,
)
from .nccl_hook import VCommProcessGroupHook


class VCommColocatedManager:
    """Coordinates atomic HBM offload / onload of NCCL ProcessGroups + DeepEP Symmetric Heaps.

    Designed as a drop-in lifecycle manager for colocated post-training frameworks
    such as veRL (`FSDPWorker.offload_actor` / `onload_actor`) and slime
    (`RayTrainGroup.offload` / `onload`), preserving 100% of CUDA Graphs and RDMA RKeys.
    """

    def __init__(
        self,
        nccl_hook: Optional[VCommProcessGroupHook] = None,
        ep_buffers: Optional[Sequence[Any]] = None,
        world_group: Optional[Any] = None,
        use_world_barrier: bool = True,
        auto_hook_deepep: bool = True,
    ) -> None:
        if auto_hook_deepep:
            enable_deepep_hook()
        self.nccl_hook = nccl_hook if nccl_hook is not None else VCommProcessGroupHook()
        self.ep_buffers: List[Any] = list(ep_buffers) if ep_buffers else []
        self.world_group = world_group
        self.use_world_barrier = bool(use_world_barrier)
        self._offloaded = False

    def _collect_ep_targets(self) -> List[Any]:
        targets: List[Any] = []
        seen = set()
        for b in self.ep_buffers:
            ad = getattr(b, "_vcomm_adapter", b)
            if id(ad) not in seen:
                seen.add(id(ad))
                targets.append(ad)
        for ad in get_live_deepep_adapters():
            # V2 NCCL GIN buffers whose nccl_comm is already tracked by nccl_hook are suspended
            # atomically inside nccl_hook.suspend_batch() — only run standalone pause() for V1 NVSHMEM!
            if isinstance(ad, VCommLiveDeepEPAdapter) and ad.backend == "v2_nccl_gin":
                continue
            if id(ad) not in seen:
                seen.add(id(ad))
                targets.append(ad)
        return targets

    def register_ep_buffer(self, buf: VCommDeepEPBuffer) -> None:
        if buf not in self.ep_buffers:
            self.ep_buffers.append(buf)

    @property
    def is_offloaded(self) -> bool:
        return self._offloaded

    def offload_actor(
        self,
        groups: Optional[Sequence[Any]] = None,
        offload_weights_fn: Optional[Callable[[], None]] = None,
        empty_cache: bool = True,
    ) -> Dict[str, Any]:
        """Transition Actor from Train -> Rollout: reclaim NCCL + DeepEP + model HBM."""
        import torch

        t0 = time.perf_counter()
        torch.cuda.synchronize()
        free_before, total_mem = torch.cuda.mem_get_info()
        used_before = total_mem - free_before

        # Pause V1 DeepEP (NVSHMEM + NVLink IPC) BEFORE suspending NCCL groups so group barriers remain active,
        # while V2 DeepEP (NCCL GIN windows) is suspended atomically inside nccl_hook.suspend_batch()!
        ep_targets = self._collect_ep_targets()
        ep_results = [buf.pause() for buf in ep_targets if not buf.is_paused]

        nccl_res = self.nccl_hook.suspend_batch(
            groups=groups,
            world_group=self.world_group,
            use_world_barrier=self.use_world_barrier,
        )

        weights_ms = 0.0
        if offload_weights_fn is not None:
            tw0 = time.perf_counter()
            offload_weights_fn()
            weights_ms = (time.perf_counter() - tw0) * 1e3

        if empty_cache:
            torch.cuda.empty_cache()

        torch.cuda.synchronize()
        free_after, _ = torch.cuda.mem_get_info()
        used_after = total_mem - free_after
        total_ms = (time.perf_counter() - t0) * 1e3
        self._offloaded = True

        return {
            "total_ms": total_ms,
            "nccl_ms": nccl_res["elapsed_ms"],
            "nccl_mode": nccl_res["mode"],
            "ep_ms": sum(r["elapsed_ms"] for r in ep_results),
            "ep_details": ep_results,
            "weights_ms": weights_ms,
            "hbm_used_before_mb": used_before / (1024.0 * 1024.0),
            "hbm_used_after_mb": used_after / (1024.0 * 1024.0),
            "hbm_reclaimed_mb": (used_before - used_after) / (1024.0 * 1024.0),
            "nccl_stats": nccl_res["stats"],
        }

    def onload_actor(
        self,
        groups: Optional[Sequence[Any]] = None,
        onload_weights_fn: Optional[Callable[[], None]] = None,
    ) -> Dict[str, Any]:
        """Transition Actor from Rollout -> Train: restore NCCL + DeepEP with 0 graph re-capture."""
        import torch

        t0 = time.perf_counter()
        torch.cuda.synchronize()

        weights_ms = 0.0
        if onload_weights_fn is not None:
            tw0 = time.perf_counter()
            onload_weights_fn()
            weights_ms = (time.perf_counter() - tw0) * 1e3

        nccl_res = self.nccl_hook.resume_batch(
            groups=groups,
            world_group=self.world_group,
            use_world_barrier=self.use_world_barrier,
        )

        ep_targets = self._collect_ep_targets()
        ep_results = [buf.resume() for buf in ep_targets if buf.is_paused]

        torch.cuda.synchronize()
        total_ms = (time.perf_counter() - t0) * 1e3
        self._offloaded = False

        return {
            "total_ms": total_ms,
            "nccl_ms": nccl_res["elapsed_ms"],
            "nccl_mode": nccl_res["mode"],
            "ep_ms": sum(r["elapsed_ms"] for r in ep_results),
            "ep_details": ep_results,
            "weights_ms": weights_ms,
            "all_rkeys_invariant": all(r["rkey_invariant"] for r in ep_results),
            "all_vas_invariant": all(r["va_invariant"] for r in ep_results),
            "nccl_stats": nccl_res["stats"],
        }


class VerlActorHookMixin:
    """Drop-in mixin for veRL `ActorRolloutRefWorker` / `FSDPWorker` / `MegatronWorker`."""

    vcomm_manager: VCommColocatedManager

    def vcomm_offload_actor(self, offload_weights_fn: Optional[Callable[[], None]] = None) -> Dict[str, Any]:
        return self.vcomm_manager.offload_actor(offload_weights_fn=offload_weights_fn)

    def vcomm_onload_actor(self, onload_weights_fn: Optional[Callable[[], None]] = None) -> Dict[str, Any]:
        return self.vcomm_manager.onload_actor(onload_weights_fn=onload_weights_fn)


class SlimeEngineHookMixin:
    """Drop-in mixin for slime `MegatronTrainRayActor` / `RayTrainGroup` sleep/wake hooks."""

    vcomm_manager: VCommColocatedManager

    def vcomm_sleep_comm(self) -> Dict[str, Any]:
        return self.vcomm_manager.offload_actor(empty_cache=True)

    def vcomm_wake_comm(self) -> Dict[str, Any]:
        return self.vcomm_manager.onload_actor()


def inject_slime_env_vars(
    env_vars: MutableMapping[str, str],
    vcomm_lib_dir: Optional[str] = None,
) -> MutableMapping[str, str]:
    """Safely prepend VComm LD_PRELOAD + library paths into slime Ray `runtime_env['env_vars']`.

    Preserves slime's `torch_memory_saver` LD_PRELOAD instead of overwriting it.
    """
    pkg_dir = Path(__file__).resolve().parent
    hook_so = os.environ.get("VCOMM_PG_HOOK_LIB", str(pkg_dir / "lib" / "libvcomm_pg_hook.so"))
    lib_dir = vcomm_lib_dir or os.environ.get("VCOMM_LIB_DIR", "/opt/vcomm/lib")
    nccl_so = str(Path(lib_dir) / "libnccl.so.2.32.7")

    preload_items = [p for p in [hook_so, nccl_so] if Path(p).is_file()]
    existing_preload = env_vars.get("LD_PRELOAD") or os.environ.get("LD_PRELOAD", "")
    for item in existing_preload.split(":"):
        if item and item not in preload_items:
            preload_items.append(item)
    if preload_items:
        env_vars["LD_PRELOAD"] = ":".join(preload_items)

    existing_ld = env_vars.get("LD_LIBRARY_PATH") or os.environ.get("LD_LIBRARY_PATH", "")
    ld_items = [lib_dir] + [p for p in existing_ld.split(":") if p and p != lib_dir]
    env_vars["LD_LIBRARY_PATH"] = ":".join(ld_items)
    env_vars.setdefault("NCCL_CUMEM_ENABLE", "1")
    env_vars.setdefault("NCCL_NET_GDR_LEVEL", "SYS")
    return env_vars
