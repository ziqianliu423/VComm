"""PyTorch ProcessGroupNCCL hook backed by VComm-NCCL SuperSlab + Heterogeneous World Barrier."""

from __future__ import annotations

import ctypes
import os
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Set

NCCL_SUSPEND_MEM = 1


class _VCommTrackedCommInfo(ctypes.Structure):
    _fields_ = [
        ("handle", ctypes.c_uint64),
        ("cuda_dev", ctypes.c_int32),
        ("n_ranks", ctypes.c_int32),
        ("rank", ctypes.c_int32),
        ("suspended", ctypes.c_int32),
        ("mem_total", ctypes.c_uint64),
        ("mem_suspend", ctypes.c_uint64),
        ("mem_persist", ctypes.c_uint64),
    ]


@dataclass
class TrackedCommInfo:
    handle: int
    cuda_dev: int
    n_ranks: int
    rank: int
    suspended: bool
    mem_total: int
    mem_suspend: int
    mem_persist: int


def _load_pg_hook_lib() -> ctypes.CDLL:
    # Prefer symbols already preloaded via LD_PRELOAD so we share the exact C++ registry
    proc_lib = ctypes.CDLL(None)
    if hasattr(proc_lib, "vcomm_pg_suspend_all"):
        lib = proc_lib
    else:
        candidates = []
        env_path = os.environ.get("VCOMM_PG_HOOK_LIB")
        if env_path:
            candidates.append(Path(env_path))
        pkg_dir = Path(__file__).resolve().parent
        candidates.append(pkg_dir / "lib" / "libvcomm_pg_hook.so")
        lib = None
        for path in candidates:
            if path.is_file():
                lib = ctypes.CDLL(str(path), mode=ctypes.RTLD_GLOBAL)
                break
        if lib is None:
            raise RuntimeError(
                "libvcomm_pg_hook.so not found. Build python/vcomm with `make -C python/vcomm` "
                "and launch with LD_PRELOAD='/path/to/libvcomm_pg_hook.so:/path/to/libnccl.so.2.32.7'."
            )

    lib.vcomm_pg_register_comm.argtypes = [ctypes.c_uint64, ctypes.c_int, ctypes.c_int, ctypes.c_int]
    lib.vcomm_pg_register_comm.restype = ctypes.c_int

    lib.vcomm_pg_set_world_comm.argtypes = [ctypes.c_uint64]
    lib.vcomm_pg_set_world_comm.restype = ctypes.c_int

    lib.vcomm_pg_get_comm_count.argtypes = [ctypes.c_int]
    lib.vcomm_pg_get_comm_count.restype = ctypes.c_int

    lib.vcomm_pg_list_comms.argtypes = [
        ctypes.c_int,
        ctypes.POINTER(_VCommTrackedCommInfo),
        ctypes.c_int,
    ]
    lib.vcomm_pg_list_comms.restype = ctypes.c_int

    lib.vcomm_pg_suspend_handles.argtypes = [
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.c_int,
        ctypes.c_uint64,
        ctypes.c_int,
    ]
    lib.vcomm_pg_suspend_handles.restype = ctypes.c_int

    lib.vcomm_pg_resume_handles.argtypes = [
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.c_int,
        ctypes.c_uint64,
    ]
    lib.vcomm_pg_resume_handles.restype = ctypes.c_int

    lib.vcomm_pg_suspend_all.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int]
    lib.vcomm_pg_suspend_all.restype = ctypes.c_int

    lib.vcomm_pg_resume_all.argtypes = [ctypes.c_int, ctypes.c_int]
    lib.vcomm_pg_resume_all.restype = ctypes.c_int

    if hasattr(lib, "vcomm_pg_enter_exclude_scope"):
        lib.vcomm_pg_enter_exclude_scope.argtypes = []
        lib.vcomm_pg_enter_exclude_scope.restype = ctypes.c_int
        lib.vcomm_pg_exit_exclude_scope.argtypes = []
        lib.vcomm_pg_exit_exclude_scope.restype = ctypes.c_int
        lib.vcomm_pg_set_comm_excluded.argtypes = [ctypes.c_uint64, ctypes.c_int]
        lib.vcomm_pg_set_comm_excluded.restype = ctypes.c_int

    lib.vcomm_pg_get_stats.argtypes = [
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
    ]
    lib.vcomm_pg_get_stats.restype = ctypes.c_int
    return lib


@contextmanager
def exclude_new_comms_scope(max_nchannels: Optional[int] = 2) -> Iterator[None]:
    """Mark any ncclComm_t created inside this block (e.g. cross-role weight-sync group) as excluded."""
    lib = _load_pg_hook_lib()
    had_max_ch = "NCCL_MAX_NCHANNELS" in os.environ
    prev_max_ch = os.environ.get("NCCL_MAX_NCHANNELS")
    if max_nchannels is not None and not had_max_ch:
        os.environ["NCCL_MAX_NCHANNELS"] = str(int(max_nchannels))
    if hasattr(lib, "vcomm_pg_enter_exclude_scope"):
        lib.vcomm_pg_enter_exclude_scope()
    try:
        yield
    finally:
        if hasattr(lib, "vcomm_pg_exit_exclude_scope"):
            lib.vcomm_pg_exit_exclude_scope()
        if max_nchannels is not None and not had_max_ch:
            os.environ.pop("NCCL_MAX_NCHANNELS", None)
        elif prev_max_ch is not None:
            os.environ["NCCL_MAX_NCHANNELS"] = prev_max_ch


class VCommProcessGroupHook:
    """High-level controller exposing VComm-NCCL suspend_batch / resume_batch to PyTorch."""

    def __init__(self, device_id: Optional[int] = None) -> None:
        self._lib = _load_pg_hook_lib()
        self.device_id = -1 if device_id is None else int(device_id)
        self.excluded_handles: Set[int] = set()

    @contextmanager
    def exclude_created_comms(self) -> Iterator[Set[int]]:
        """Mark any ncclComm_t initialized inside this block (e.g. slime weight-sync group) as excluded."""
        before = {c.handle for c in self.list_comms()}
        newly_excluded: Set[int] = set()
        try:
            yield newly_excluded
        finally:
            after = {c.handle for c in self.list_comms()}
            newly_excluded.update(after - before)
            self.excluded_handles.update(newly_excluded)

    def _effective_device(self) -> int:
        if self.device_id >= 0:
            return self.device_id
        try:
            import torch

            if torch.cuda.is_available():
                return int(torch.cuda.current_device())
        except Exception:
            pass
        return -1

    def comm_count(self) -> int:
        return int(self._lib.vcomm_pg_get_comm_count(self._effective_device()))

    def list_comms(self) -> List[TrackedCommInfo]:
        dev = self._effective_device()
        n = max(self._lib.vcomm_pg_get_comm_count(dev), 1)
        buf = (_VCommTrackedCommInfo * n)()
        written = int(self._lib.vcomm_pg_list_comms(dev, buf, n))
        out: List[TrackedCommInfo] = []
        for i in range(written):
            c = buf[i]
            out.append(
                TrackedCommInfo(
                    handle=int(c.handle),
                    cuda_dev=int(c.cuda_dev),
                    n_ranks=int(c.n_ranks),
                    rank=int(c.rank),
                    suspended=bool(c.suspended),
                    mem_total=int(c.mem_total),
                    mem_suspend=int(c.mem_suspend),
                    mem_persist=int(c.mem_persist),
                )
            )
        return out

    def set_world_comm(self, handle: int) -> None:
        self._lib.vcomm_pg_set_world_comm(ctypes.c_uint64(handle))

    def get_mem_stats(self) -> Dict[str, Any]:
        dev = self._effective_device()
        tot = ctypes.c_uint64(0)
        susp = ctypes.c_uint64(0)
        pers = ctypes.c_uint64(0)
        pay = ctypes.c_uint64(0)
        arena = ctypes.c_uint64(0)
        n_act = ctypes.c_int(0)
        n_susp = ctypes.c_int(0)
        self._lib.vcomm_pg_get_stats(
            dev,
            ctypes.byref(tot),
            ctypes.byref(susp),
            ctypes.byref(pers),
            ctypes.byref(pay),
            ctypes.byref(arena),
            ctypes.byref(n_act),
            ctypes.byref(n_susp),
        )
        return {
            "total_bytes": int(tot.value),
            "suspendable_bytes": int(susp.value),
            "persist_bytes": int(pers.value),
            "offload_payload_bytes": int(pay.value),
            "host_arena_bytes": int(arena.value),
            "active_comms": int(n_act.value),
            "suspended_comms": int(n_susp.value),
        }

    mem_stats = get_mem_stats

    def suspend_batch(
        self,
        groups: Optional[Sequence[Any]] = None,
        world_group: Optional[Any] = None,
        use_world_barrier: bool = True,
        flags: int = NCCL_SUSPEND_MEM,
        exclude_handles: Optional[Sequence[int]] = None,
        handles: Optional[Sequence[int]] = None,
    ) -> Dict[str, Any]:
        """Suspend NCCL dynamic HBM across tracked ProcessGroups in one coalesced batch."""
        t0 = time.perf_counter()

        # If PyTorch was built with patches/pytorch_pg_nccl_vcomm.patch and explicit groups are passed, use it directly
        if groups is not None and handles is None:
            try:
                from torch.distributed import ProcessGroupNCCL  # type: ignore

                native_fn = getattr(ProcessGroupNCCL, "suspend_batch", None)
                if native_fn is not None and not isinstance(native_fn, _PatchedMethodMarker):
                    native_fn(list(groups), world_group, flags)
                    dt_ms = (time.perf_counter() - t0) * 1e3
                    return {"elapsed_ms": dt_ms, "mode": "native_pybind", "stats": self.get_mem_stats()}
            except Exception:
                pass

        excl = set(self.excluded_handles)
        if exclude_handles:
            excl.update(int(h) for h in exclude_handles)
        allow = {int(h) for h in handles} if handles is not None else None
        if excl or allow is not None:
            active = [
                c
                for c in self.list_comms()
                if not c.suspended and c.handle not in excl and (allow is None or c.handle in allow)
            ]
            if not active:
                return {"elapsed_ms": 0.0, "mode": "filtered_noop", "stats": self.get_mem_stats()}
            arr = (ctypes.c_uint64 * len(active))(*(c.handle for c in active))
            max_nr = max(c.n_ranks for c in active)
            world_h = 0
            if use_world_barrier:
                wc_cands = [c for c in active if c.n_ranks == max_nr]
                if wc_cands and all(c.n_ranks <= max_nr for c in active):
                    world_h = wc_cands[0].handle
            rc = int(self._lib.vcomm_pg_suspend_handles(arr, len(active), ctypes.c_uint64(world_h), int(flags)))
            dt_ms = (time.perf_counter() - t0) * 1e3
            if rc != 0:
                raise RuntimeError(f"vcomm_pg_suspend_handles failed with ncclResult_t={rc}")
            return {
                "elapsed_ms": dt_ms,
                "mode": "world_barrier" if world_h else "parallel_subgroup_barrier",
                "stats": self.get_mem_stats(),
            }

        dev = self._effective_device()
        proc = ctypes.CDLL(None)
        if not hasattr(proc, "ncclCommSuspendBatch") and hasattr(proc, "ncclCommSuspend"):
            fn_s = proc.ncclCommSuspend
            fn_s.argtypes = [ctypes.c_void_p, ctypes.c_int]
            fn_s.restype = ctypes.c_int
            targets = [c for c in self.list_comms() if c.handle not in excl and c.handle not in getattr(self, "_py_susp", set())]
            for c in targets:
                rc = int(fn_s(ctypes.c_void_p(c.handle), int(flags)))
                if rc != 0:
                    raise RuntimeError(f"ncclCommSuspend failed with ncclResult_t={rc}")
            self._py_susp = getattr(self, "_py_susp", set()) | {c.handle for c in targets}
            return {"elapsed_ms": (time.perf_counter() - t0) * 1e3, "mode": "upstream_serial", "stats": self.get_mem_stats()}

        rc = int(self._lib.vcomm_pg_suspend_all(dev, 1 if use_world_barrier else 0, int(flags)))
        dt_ms = (time.perf_counter() - t0) * 1e3
        if rc != 0:
            raise RuntimeError(f"vcomm_pg_suspend_all failed with ncclResult_t={rc}")
        return {
            "elapsed_ms": dt_ms,
            "mode": "world_barrier" if use_world_barrier else "parallel_subgroup_barrier",
            "stats": self.get_mem_stats(),
        }

    def resume_batch(
        self,
        groups: Optional[Sequence[Any]] = None,
        world_group: Optional[Any] = None,
        use_world_barrier: bool = True,
        exclude_handles: Optional[Sequence[int]] = None,
        handles: Optional[Sequence[int]] = None,
    ) -> Dict[str, Any]:
        """Resume suspended NCCL ProcessGroups with SuperSlab VMM + Umbrella DMA-BUF MR."""
        t0 = time.perf_counter()

        if groups is not None and handles is None:
            try:
                from torch.distributed import ProcessGroupNCCL  # type: ignore

                native_fn = getattr(ProcessGroupNCCL, "resume_batch", None)
                if native_fn is not None and not isinstance(native_fn, _PatchedMethodMarker):
                    native_fn(list(groups), world_group)
                    dt_ms = (time.perf_counter() - t0) * 1e3
                    return {"elapsed_ms": dt_ms, "mode": "native_pybind", "stats": self.get_mem_stats()}
            except Exception:
                pass

        excl = set(self.excluded_handles)
        if exclude_handles:
            excl.update(int(h) for h in exclude_handles)
        allow = {int(h) for h in handles} if handles is not None else None
        if excl or allow is not None:
            susp = [
                c
                for c in self.list_comms()
                if c.suspended and c.handle not in excl and (allow is None or c.handle in allow)
            ]
            if not susp:
                return {"elapsed_ms": 0.0, "mode": "filtered_noop", "stats": self.get_mem_stats()}
            arr = (ctypes.c_uint64 * len(susp))(*(c.handle for c in susp))
            max_nr = max(c.n_ranks for c in susp)
            world_h = 0
            if use_world_barrier:
                wc_cands = [c for c in susp if c.n_ranks == max_nr]
                if wc_cands and all(c.n_ranks <= max_nr for c in susp):
                    world_h = wc_cands[0].handle
            rc = int(self._lib.vcomm_pg_resume_handles(arr, len(susp), ctypes.c_uint64(world_h)))
            dt_ms = (time.perf_counter() - t0) * 1e3
            if rc != 0:
                raise RuntimeError(f"vcomm_pg_resume_handles failed with ncclResult_t={rc}")
            return {
                "elapsed_ms": dt_ms,
                "mode": "world_barrier" if world_h else "parallel_subgroup_barrier",
                "stats": self.get_mem_stats(),
            }

        dev = self._effective_device()
        proc = ctypes.CDLL(None)
        if not hasattr(proc, "ncclCommResumeBatch") and hasattr(proc, "ncclCommResume"):
            fn_r = proc.ncclCommResume
            fn_r.argtypes = [ctypes.c_void_p]
            fn_r.restype = ctypes.c_int
            py_s = getattr(self, "_py_susp", set())
            targets = [c for c in self.list_comms() if c.handle not in excl and (c.suspended or c.handle in py_s)]
            for c in targets:
                rc = int(fn_r(ctypes.c_void_p(c.handle)))
                if rc != 0:
                    raise RuntimeError(f"ncclCommResume failed with ncclResult_t={rc}")
            self._py_susp = set()
            return {"elapsed_ms": (time.perf_counter() - t0) * 1e3, "mode": "upstream_serial", "stats": self.get_mem_stats()}

        rc = int(self._lib.vcomm_pg_resume_all(dev, 1 if use_world_barrier else 0))
        dt_ms = (time.perf_counter() - t0) * 1e3
        if rc != 0:
            raise RuntimeError(f"vcomm_pg_resume_all failed with ncclResult_t={rc}")
        return {
            "elapsed_ms": dt_ms,
            "mode": "world_barrier" if use_world_barrier else "parallel_subgroup_barrier",
            "stats": self.get_mem_stats(),
        }


class _PatchedMethodMarker:
    def __init__(self, fn: Any) -> None:
        self._fn = fn

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self._fn(*args, **kwargs)


_DEFAULT_HOOK: Optional[VCommProcessGroupHook] = None


def _get_default_hook() -> VCommProcessGroupHook:
    global _DEFAULT_HOOK
    if _DEFAULT_HOOK is None:
        _DEFAULT_HOOK = VCommProcessGroupHook()
    return _DEFAULT_HOOK


def suspend_process_groups(
    groups: Optional[Sequence[Any]] = None,
    world_group: Optional[Any] = None,
    use_world_barrier: bool = True,
) -> Dict[str, Any]:
    return _get_default_hook().suspend_batch(
        groups=groups, world_group=world_group, use_world_barrier=use_world_barrier
    )


def resume_process_groups(
    groups: Optional[Sequence[Any]] = None,
    world_group: Optional[Any] = None,
    use_world_barrier: bool = True,
) -> Dict[str, Any]:
    return _get_default_hook().resume_batch(
        groups=groups, world_group=world_group, use_world_barrier=use_world_barrier
    )


def monkey_patch_torch_distributed() -> VCommProcessGroupHook:
    """Bind `suspend_batch` / `resume_batch` directly onto `torch.distributed` and `ProcessGroupNCCL`."""
    import torch.distributed as dist

    hook = _get_default_hook()
    dist.suspend_batch = _PatchedMethodMarker(hook.suspend_batch)  # type: ignore[attr-defined]
    dist.resume_batch = _PatchedMethodMarker(hook.resume_batch)  # type: ignore[attr-defined]
    pg_cls = getattr(dist, "ProcessGroupNCCL", None)
    if pg_cls is not None:
        try:
            if not hasattr(pg_cls, "suspend_batch"):
                setattr(pg_cls, "suspend_batch", staticmethod(_PatchedMethodMarker(hook.suspend_batch)))
            if not hasattr(pg_cls, "resume_batch"):
                setattr(pg_cls, "resume_batch", staticmethod(_PatchedMethodMarker(hook.resume_batch)))
        except TypeError:
            # C++ pybind11 extension types reject setattr unless compiled with patches/pytorch_pg_nccl_vcomm.patch
            pass
    return hook
