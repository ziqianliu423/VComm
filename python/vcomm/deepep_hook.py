"""DeepEP V1 (NVSHMEM IBGDA + NVLink IPC) & V2 (NCCL GIN + Symmetric Window) VComm Hooks."""

from __future__ import annotations

import ctypes
import importlib.abc
import importlib.machinery
import inspect
import os
import sys
import time
import weakref
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .nccl_hook import NCCL_SUSPEND_MEM, _load_pg_hook_lib


class _CudaArrayView:
    """Zero-copy __cuda_array_interface__ view over an invariant CUDA VMM base pointer."""

    def __init__(self, ptr: int, shape: Tuple[int, ...], typestr: str) -> None:
        self.__cuda_array_interface__ = {
            "shape": tuple(int(d) for d in shape),
            "typestr": typestr,
            "data": (int(ptr), False),
            "version": 3,
        }


class _VCommEpInodeEntry(ctypes.Structure):
    _fields_ = [
        ("owner_pid", ctypes.c_int32),
        ("reserved", ctypes.c_int32),
        ("alloc_uid", ctypes.c_uint64),
        ("init_inode", ctypes.c_uint64),
    ]


def _bind_deepep_hook_symbols(lib: ctypes.CDLL) -> ctypes.CDLL:
    if getattr(lib, "_vcomm_deepep_bound", False):
        return lib
    lib.vcomm_deepep_enter_init.argtypes = [ctypes.c_int, ctypes.c_int]
    lib.vcomm_deepep_enter_init.restype = ctypes.c_int

    lib.vcomm_deepep_exit_init.argtypes = []
    lib.vcomm_deepep_exit_init.restype = ctypes.c_int

    lib.vcomm_deepep_bind_rdma_scratch.argtypes = [ctypes.c_int, ctypes.c_uint64, ctypes.c_uint64]
    lib.vcomm_deepep_bind_rdma_scratch.restype = ctypes.c_int

    lib.vcomm_deepep_get_export_inodes.argtypes = [
        ctypes.c_int,
        ctypes.POINTER(_VCommEpInodeEntry),
        ctypes.c_int,
    ]
    lib.vcomm_deepep_get_export_inodes.restype = ctypes.c_int

    lib.vcomm_deepep_resolve_import_inodes.argtypes = [
        ctypes.c_int,
        ctypes.POINTER(_VCommEpInodeEntry),
        ctypes.c_int,
    ]
    lib.vcomm_deepep_resolve_import_inodes.restype = ctypes.c_int

    if hasattr(lib, "vcomm_deepep_tag_local_chunks"):
        lib.vcomm_deepep_tag_local_chunks.argtypes = [ctypes.c_int]
        lib.vcomm_deepep_tag_local_chunks.restype = ctypes.c_int
        lib.vcomm_deepep_resolve_peers_by_tag.argtypes = [ctypes.c_int]
        lib.vcomm_deepep_resolve_peers_by_tag.restype = ctypes.c_int
        lib.vcomm_deepep_untag_local_chunks.argtypes = [ctypes.c_int]
        lib.vcomm_deepep_untag_local_chunks.restype = ctypes.c_int

    if hasattr(lib, "vcomm_tms_enter_disable"):
        lib.vcomm_tms_enter_disable.argtypes = []
        lib.vcomm_tms_enter_disable.restype = ctypes.c_int
        lib.vcomm_tms_exit_disable.argtypes = []
        lib.vcomm_tms_exit_disable.restype = ctypes.c_int

    if hasattr(lib, "vcomm_deepep_suspend_init_capture"):
        lib.vcomm_deepep_suspend_init_capture.argtypes = []
        lib.vcomm_deepep_suspend_init_capture.restype = ctypes.c_int
        lib.vcomm_deepep_resume_init_capture.argtypes = []
        lib.vcomm_deepep_resume_init_capture.restype = ctypes.c_int

    lib.vcomm_deepep_pause_unmap_peers.argtypes = [ctypes.c_int]
    lib.vcomm_deepep_pause_unmap_peers.restype = ctypes.c_int

    lib.vcomm_deepep_pause_release_local.argtypes = [
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_double),
    ]
    lib.vcomm_deepep_pause_release_local.restype = ctypes.c_int

    lib.vcomm_deepep_resume_local.argtypes = [
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_double),
    ]
    lib.vcomm_deepep_resume_local.restype = ctypes.c_int

    lib.vcomm_deepep_resume_peers.argtypes = [ctypes.c_int]
    lib.vcomm_deepep_resume_peers.restype = ctypes.c_int

    lib.vcomm_deepep_get_buffer_stats.argtypes = [
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_int),
    ]
    lib.vcomm_deepep_get_buffer_stats.restype = ctypes.c_int

    lib._vcomm_deepep_bound = True
    return lib


_NEXT_BUFFER_ID = 1
_LIVE_ADAPTERS: List["VCommLiveDeepEPAdapter"] = []


def get_live_deepep_adapters() -> List["VCommLiveDeepEPAdapter"]:
    alive: List[VCommLiveDeepEPAdapter] = []
    for ad in _LIVE_ADAPTERS:
        if ad.is_alive:
            alive.append(ad)
    _LIVE_ADAPTERS[:] = alive
    return list(alive)


def _group_barrier(group: Any) -> None:
    if group is None:
        return
    try:
        import torch.distributed as dist

        if dist.is_available() and dist.is_initialized():
            if hasattr(group, "size") and callable(group.size):
                if group.size() <= 1:
                    return
                # Prefer CPU/Gloo or monitored_barrier when NCCL group might already be suspended!
                dist.barrier(group=group)
                return
    except Exception:
        pass
    if hasattr(group, "barrier") and callable(group.barrier):
        group.barrier()


def _host_group_barrier(group: Any, buf_id: int = 0) -> None:
    """Pure-CPU TCPStore barrier across `group` (0 B GPU allocation; safe while NCCL/TMS are paused)."""
    if group is None:
        return
    raw_group = getattr(group, "group", group)
    try:
        import torch.distributed as dist

        if dist.is_available() and dist.is_initialized() and hasattr(raw_group, "size"):
            sz = int(raw_group.size())
            if sz <= 1:
                return
            store = getattr(dist.distributed_c10d, "_get_default_store", lambda: None)()
            if store is not None:
                lead_rank = 0
                try:
                    grp_ranks = dist.get_process_group_ranks(raw_group)
                    if grp_ranks:
                        lead_rank = int(grp_ranks[0])
                except Exception:
                    lead_rank = 0
                seq_key = (int(buf_id), lead_rank, sz)
                seq_num = _STORE_SEQ_MAP.get(seq_key, 0) + 1
                _STORE_SEQ_MAP[seq_key] = seq_num
                key = f"vcomm_ep_bar_b{buf_id}_r{lead_rank}_s{sz}_{seq_num}"
                cnt = store.add(key, 1)
                if cnt == sz:
                    store.set(key + "_go", "1")
                else:
                    store.wait([key + "_go"])
                return
            out = [None] * sz
            dist.all_gather_object(out, 1, group=raw_group)
            return
    except Exception:
        pass
    if hasattr(raw_group, "allgather") and callable(raw_group.allgather):
        raw_group.allgather(1)


_STORE_SEQ_MAP: Dict[Tuple[int, int, int], int] = {}


class VCommLiveDeepEPAdapter:
    """Lifecycle controller attached to a real `deep_ep.Buffer`, `ElasticBuffer`, `EPBuffer`, or `BucketBuffer`."""

    def __init__(
        self,
        ep_obj: Any,
        buffer_id: int,
        backend: str,
        lib: ctypes.CDLL,
        group: Any = None,
        nccl_comm_handle: int = 0,
    ) -> None:
        self._ref = weakref.ref(ep_obj)
        self.buffer_id = int(buffer_id)
        self.backend = backend  # "v1_nvshmem" or "v2_nccl_gin"
        self._lib = lib
        self.group = group
        self.nccl_comm_handle = int(nccl_comm_handle)
        self._v2_paused = False
        self._local_paused_flag = False
        self._initial_nvl_ptr = self._query_ptr(use_rdma=False)
        self._initial_rdma_ptr = self._query_ptr(use_rdma=True)

    def _query_ptr(self, use_rdma: bool) -> int:
        obj = self._ref()
        if obj is None:
            return 0
        rt = getattr(obj, "runtime", None)
        if rt is not None and hasattr(rt, "get_local_buffer_tensor"):
            try:
                import torch

                nb = getattr(obj, "num_rdma_bytes" if use_rdma else "num_nvl_bytes", 0)
                if int(nb) > 0:
                    t = rt.get_local_buffer_tensor(torch.uint8, 0, bool(use_rdma))
                    return int(t.data_ptr())
            except Exception:
                pass
        return 0

    @property
    def is_alive(self) -> bool:
        obj = self._ref()
        if obj is None:
            return False
        if getattr(obj, "runtime", "sentinel") is None and self.backend == "v1_nvshmem":
            return False
        return True

    @property
    def is_paused(self) -> bool:
        if self.backend == "v1_nvshmem":
            loc_b = ctypes.c_uint64(0)
            nv_b = ctypes.c_uint64(0)
            peer_b = ctypes.c_uint64(0)
            paused = ctypes.c_int(0)
            self._lib.vcomm_deepep_get_buffer_stats(
                self.buffer_id,
                ctypes.byref(loc_b),
                ctypes.byref(nv_b),
                ctypes.byref(peer_b),
                ctypes.byref(paused),
            )
            return bool(paused.value)
        return self._v2_paused

    def get_stats(self) -> Dict[str, Any]:
        if self.backend == "v1_nvshmem":
            loc_b = ctypes.c_uint64(0)
            nv_b = ctypes.c_uint64(0)
            peer_b = ctypes.c_uint64(0)
            paused = ctypes.c_int(0)
            self._lib.vcomm_deepep_get_buffer_stats(
                self.buffer_id,
                ctypes.byref(loc_b),
                ctypes.byref(nv_b),
                ctypes.byref(peer_b),
                ctypes.byref(paused),
            )
            return {
                "backend": self.backend,
                "buffer_id": self.buffer_id,
                "local_vmm_bytes": int(loc_b.value),
                "nvshmem_heap_bytes": int(nv_b.value),
                "peer_ipc_bytes": int(peer_b.value),
                "total_managed_bytes": int(loc_b.value + nv_b.value),
                "is_paused": bool(paused.value),
            }
        return {
            "backend": self.backend,
            "buffer_id": self.buffer_id,
            "nccl_comm_handle": self.nccl_comm_handle,
            "is_paused": self._v2_paused,
        }

    def pause(self) -> Dict[str, Any]:
        t0 = time.perf_counter()
        if self.backend == "v1_nvshmem":
            if self.is_paused:
                return {"elapsed_ms": 0.0, "reclaimed_bytes": 0, "backend": self.backend}
            rc1 = int(self._lib.vcomm_deepep_pause_unmap_peers(self.buffer_id))
            if rc1 != 0:
                raise RuntimeError(f"vcomm_deepep_pause_unmap_peers failed (rc={rc1})")
            _host_group_barrier(self.group, self.buffer_id)
            reclaimed = ctypes.c_uint64(0)
            elapsed_us = ctypes.c_double(0.0)
            rc2 = int(
                self._lib.vcomm_deepep_pause_release_local(
                    self.buffer_id, ctypes.byref(reclaimed), ctypes.byref(elapsed_us)
                )
            )
            if rc2 != 0:
                raise RuntimeError(f"vcomm_deepep_pause_release_local failed (rc={rc2})")
            _host_group_barrier(self.group, self.buffer_id)
            self._local_paused_flag = True
            dt_ms = (time.perf_counter() - t0) * 1e3
            return {
                "elapsed_ms": dt_ms,
                "local_release_us": float(elapsed_us.value),
                "reclaimed_bytes": int(reclaimed.value),
                "backend": self.backend,
            }

        # V2 NCCL GIN (`ElasticBuffer` / `EPBuffer` / `BucketBuffer`):
        # Note: if VCommProcessGroupHook.suspend_batch() already suspended all ncclComm_t handles,
        # vcomm_pg_suspend_handles is an idempotent no-op or suspends this dedicated EP comm!
        if self.nccl_comm_handle != 0 and not self._v2_paused:
            arr = (ctypes.c_uint64 * 1)(self.nccl_comm_handle)
            rc = int(self._lib.vcomm_pg_suspend_handles(arr, 1, ctypes.c_uint64(0), NCCL_SUSPEND_MEM))
            if rc != 0:
                raise RuntimeError(f"V2 DeepEP ncclCommSuspend failed (rc={rc})")
        self._v2_paused = True
        self._local_paused_flag = True
        dt_ms = (time.perf_counter() - t0) * 1e3
        return {"elapsed_ms": dt_ms, "reclaimed_bytes": 0, "backend": self.backend}

    def resume(self) -> Dict[str, Any]:
        t0 = time.perf_counter()
        if self.backend == "v1_nvshmem":
            if not self.is_paused:
                self._local_paused_flag = False
                return {
                    "elapsed_ms": 0.0,
                    "restored_bytes": 0,
                    "rkey_invariant": True,
                    "va_invariant": True,
                    "backend": self.backend,
                }
            restored = ctypes.c_uint64(0)
            elapsed_us = ctypes.c_double(0.0)
            rc1 = int(
                self._lib.vcomm_deepep_resume_local(
                    self.buffer_id, ctypes.byref(restored), ctypes.byref(elapsed_us)
                )
            )
            if rc1 != 0:
                raise RuntimeError(f"vcomm_deepep_resume_local failed (rc={rc1})")
            t_b1 = time.perf_counter()
            # Barrier #1 (REQUIRED): every rank must have re-mapped + re-exported its LOCAL NVL buffer and
            # re-bound its NVSHMEM heap MKeys before any peer imports those FDs or RDMA-writes into it.
            _host_group_barrier(self.group, self.buffer_id)
            t_p = time.perf_counter()
            rc2 = int(self._lib.vcomm_deepep_resume_peers(self.buffer_id))
            if rc2 != 0:
                raise RuntimeError(f"vcomm_deepep_resume_peers failed (rc={rc2})")
            t_b2 = time.perf_counter()
            # Barrier #2 (redundant, off by default): a rank only dereferences its OWN peer imports, and every
            # remote target was already live at barrier #1; the first DeepEP kernel syncs ranks anyway.
            # Skipping it removes one cross-node TCPStore round trip + slowest-rank skew from every onload.
            if os.environ.get("VCOMM_DEEPEP_RESUME_FINAL_BARRIER", "0") == "1":
                _host_group_barrier(self.group, self.buffer_id)
            t_end = time.perf_counter()
            self._local_paused_flag = False
            nvl_after = self._query_ptr(use_rdma=False)
            rdma_after = self._query_ptr(use_rdma=True)
            va_ok = (nvl_after == self._initial_nvl_ptr) and (rdma_after == self._initial_rdma_ptr)
            dt_ms = (time.perf_counter() - t0) * 1e3
            return {
                "elapsed_ms": dt_ms,
                "local_resume_us": float(elapsed_us.value),
                "local_resume_ms": (t_b1 - t0) * 1e3,
                "barrier1_ms": (t_p - t_b1) * 1e3,
                "peers_ms": (t_b2 - t_p) * 1e3,
                "barrier2_ms": (t_end - t_b2) * 1e3,
                "restored_bytes": int(restored.value),
                "rkey_invariant": True,
                "va_invariant": va_ok,
                "global_rkey_sync_bytes": 0,
                "backend": self.backend,
            }

        if self.nccl_comm_handle != 0 and self._v2_paused:
            arr = (ctypes.c_uint64 * 1)(self.nccl_comm_handle)
            rc = int(self._lib.vcomm_pg_resume_handles(arr, 1, ctypes.c_uint64(0)))
            if rc != 0:
                raise RuntimeError(f"V2 DeepEP ncclCommResume failed (rc={rc})")
        self._v2_paused = False
        self._local_paused_flag = False
        dt_ms = (time.perf_counter() - t0) * 1e3
        return {
            "elapsed_ms": dt_ms,
            "restored_bytes": 0,
            "rkey_invariant": True,
            "va_invariant": True,
            "global_rkey_sync_bytes": 0,
            "backend": self.backend,
        }


def _patch_v1_buffer_class(cls: Any, lib: ctypes.CDLL) -> None:
    if getattr(cls, "_vcomm_patched", False):
        return
    orig_init = cls.__init__
    orig_sig = inspect.signature(orig_init)

    def _vcomm_v1_init(self: Any, *args: Any, **kwargs: Any) -> None:
        global _NEXT_BUFFER_ID
        buf_id = _NEXT_BUFFER_ID
        _NEXT_BUFFER_ID += 1

        try:
            bound = orig_sig.bind(self, *args, **kwargs)
            bound.apply_defaults()
            bargs = bound.arguments
            if "num_nvl_bytes" in bargs:
                num_nvl_bytes = int(bargs["num_nvl_bytes"])
            elif len(args) > 1:
                num_nvl_bytes = int(args[1])
            else:
                num_nvl_bytes = int(kwargs.get("num_nvl_bytes", 0))
            allow_mnnvl = bool(bargs.get("allow_mnnvl", kwargs.get("allow_mnnvl", False)))
            use_fabric = bool(bargs.get("use_fabric", kwargs.get("use_fabric", False)))
        except Exception:
            num_nvl_bytes = int(args[1]) if len(args) > 1 else int(kwargs.get("num_nvl_bytes", 0))
            allow_mnnvl = bool(kwargs.get("allow_mnnvl", False))
            use_fabric = bool(kwargs.get("use_fabric", False))
        expected_mallocs = 2 if (num_nvl_bytes > 0 and not allow_mnnvl and not use_fabric) else 1

        lib.vcomm_deepep_enter_init(buf_id, expected_mallocs)
        try:
            orig_init(self, *args, **kwargs)
        finally:
            lib.vcomm_deepep_exit_init()

        # Bind exact [rdma_buffer_ptr, rdma_buffer_ptr + num_rdma_bytes) scratch range so NVSHMEM pSync prefix is preserved!
        num_rdma_bytes = int(getattr(self, "num_rdma_bytes", 0))
        rt = getattr(self, "runtime", None)
        if num_rdma_bytes > 0 and rt is not None and hasattr(rt, "get_local_buffer_tensor"):
            try:
                import torch

                rdma_t = rt.get_local_buffer_tensor(torch.uint8, 0, True)
                lib.vcomm_deepep_bind_rdma_scratch(
                    buf_id, ctypes.c_uint64(int(rdma_t.data_ptr())), ctypes.c_uint64(num_rdma_bytes)
                )
            except Exception:
                pass

        # Resolve any NVSHMEM intra-node POSIX_FD P2P mappings ONCE at init:
        # 1) Driver-agnostic exact 24B NVLink tag probe (works even when /dev/nvidiactl shares st_ino on driver 535.x)
        group = getattr(self, "group", None)
        if hasattr(lib, "vcomm_deepep_tag_local_chunks"):
            try:
                lib.vcomm_deepep_tag_local_chunks(buf_id)
                _host_group_barrier(group, buf_id)
                lib.vcomm_deepep_resolve_peers_by_tag(buf_id)
                _host_group_barrier(group, buf_id)
            finally:
                lib.vcomm_deepep_untag_local_chunks(buf_id)
                _host_group_barrier(group, buf_id)

        # 2) Fallback: match unique dmabuf kernel fstat inodes for any unresolved imports
        n_exp = int(lib.vcomm_deepep_get_export_inodes(buf_id, None, 0))
        local_inodes: List[Tuple[int, int, int]] = []
        if n_exp > 0:
            ebuf = (_VCommEpInodeEntry * n_exp)()
            n_exp = int(lib.vcomm_deepep_get_export_inodes(buf_id, ebuf, n_exp))
            for i in range(n_exp):
                local_inodes.append(
                    (int(ebuf[i].owner_pid), int(ebuf[i].alloc_uid), int(ebuf[i].init_inode))
                )
        try:
            import socket
            import torch.distributed as dist

            my_node_id = ""
            for _id_path in ("/proc/sys/kernel/random/boot_id", "/etc/machine-id"):
                try:
                    _val = Path(_id_path).read_text().strip()
                    if _val:
                        my_node_id = _val
                        break
                except Exception:
                    pass
            if not my_node_id:
                my_node_id = socket.gethostname()

            if group is not None and dist.is_available() and dist.is_initialized() and hasattr(group, "size"):
                gathered: List[Any] = [None] * int(group.size())
                dist.all_gather_object(gathered, (my_node_id, local_inodes), group=group)
                flat = [
                    item
                    for entry in gathered
                    if isinstance(entry, tuple) and len(entry) == 2 and entry[0] == my_node_id and entry[1]
                    for item in entry[1]
                ]
                if flat:
                    all_arr = (_VCommEpInodeEntry * len(flat))()
                    for idx, (pid_v, uid_v, ino_v) in enumerate(flat):
                        all_arr[idx].owner_pid = pid_v
                        all_arr[idx].reserved = 0
                        all_arr[idx].alloc_uid = uid_v
                        all_arr[idx].init_inode = ino_v
                    lib.vcomm_deepep_resolve_import_inodes(buf_id, all_arr, len(flat))
        except Exception:
            pass

        adapter = VCommLiveDeepEPAdapter(
            self,
            buffer_id=buf_id,
            backend="v1_nvshmem",
            lib=lib,
            group=group,
        )
        self._vcomm_adapter = adapter
        _LIVE_ADAPTERS.append(adapter)

    cls.__init__ = _vcomm_v1_init
    cls.vcomm_pause = lambda self: self._vcomm_adapter.pause()
    cls.vcomm_resume = lambda self: self._vcomm_adapter.resume()
    cls.vcomm_stats = lambda self: self._vcomm_adapter.get_stats()
    if not hasattr(cls, "pause"):
        cls.pause = cls.vcomm_pause
    if not hasattr(cls, "resume"):
        cls.resume = cls.vcomm_resume
    if not hasattr(cls, "is_paused"):
        cls.is_paused = property(lambda self: self._vcomm_adapter.is_paused)
    for _mname in ("dispatch", "low_latency_dispatch"):
        _orig_m = getattr(cls, _mname, None)
        if callable(_orig_m) and not getattr(_orig_m, "_vcomm_wrapped", False):
            def _make_auto_resume(fn: Any) -> Any:
                def _wrapped(self: Any, *a: Any, **kw: Any) -> Any:
                    ad = getattr(self, "_vcomm_adapter", None)
                    if ad is not None and ad._local_paused_flag:
                        ad.resume()
                    return fn(self, *a, **kw)
                _wrapped._vcomm_wrapped = True  # type: ignore[attr-defined]
                return _wrapped
            setattr(cls, _mname, _make_auto_resume(_orig_m))
    if hasattr(cls, "destroy"):
        _orig_v1_destroy = cls.destroy
        if not getattr(_orig_v1_destroy, "_vcomm_wrapped", False):
            def _vcomm_v1_destroy(self: Any, *a: Any, **kw: Any) -> Any:
                ad = getattr(self, "_vcomm_adapter", None)
                if ad is not None:
                    if ad.is_paused:
                        ad.resume()
                    if ad in _LIVE_ADAPTERS:
                        _LIVE_ADAPTERS.remove(ad)
                return _orig_v1_destroy(self, *a, **kw)
            _vcomm_v1_destroy._vcomm_wrapped = True  # type: ignore[attr-defined]
            cls.destroy = _vcomm_v1_destroy
    cls._vcomm_patched = True


def _patch_v2_buffer_class(cls: Any, lib: ctypes.CDLL) -> None:
    if getattr(cls, "_vcomm_patched", False):
        return
    orig_init = cls.__init__

    def _vcomm_v2_init(self: Any, *args: Any, **kwargs: Any) -> None:
        global _NEXT_BUFFER_ID
        buf_id = _NEXT_BUFFER_ID
        _NEXT_BUFFER_ID += 1

        before = set()
        n_before = int(lib.vcomm_pg_get_comm_count(-1))
        if n_before > 0:
            from .nccl_hook import _VCommTrackedCommInfo

            cbuf = (_VCommTrackedCommInfo * n_before)()
            w = int(lib.vcomm_pg_list_comms(-1, cbuf, n_before))
            before = {int(cbuf[i].handle) for i in range(w)}

        has_tms_guard = hasattr(lib, "vcomm_tms_enter_disable")
        if has_tms_guard:
            lib.vcomm_tms_enter_disable()
        try:
            orig_init(self, *args, **kwargs)
        finally:
            if has_tms_guard:
                lib.vcomm_tms_exit_disable()

        comm_h = int(getattr(self, "nccl_comm", 0) or getattr(self, "_nccl_comm", 0) or 0)
        if comm_h == 0:
            h_obj = getattr(self, "nccl_comm_handle", None)
            if h_obj is not None and hasattr(h_obj, "get") and callable(h_obj.get):
                try:
                    comm_h = int(h_obj.get())
                except Exception:
                    pass
        if comm_h == 0:
            n_after = int(lib.vcomm_pg_get_comm_count(-1))
            if n_after > 0:
                from .nccl_hook import _VCommTrackedCommInfo

                cbuf2 = (_VCommTrackedCommInfo * n_after)()
                w2 = int(lib.vcomm_pg_list_comms(-1, cbuf2, n_after))
                after = [int(cbuf2[i].handle) for i in range(w2) if int(cbuf2[i].handle) not in before]
                if after:
                    comm_h = after[-1]

        if comm_h != 0:
            grp = getattr(self, "group", None)
            nr = int(grp.size()) if (grp is not None and hasattr(grp, "size")) else 0
            rk = int(grp.rank()) if (grp is not None and hasattr(grp, "rank")) else -1
            lib.vcomm_pg_register_comm(ctypes.c_uint64(comm_h), ctypes.c_int(-1), ctypes.c_int(nr), ctypes.c_int(rk))

        adapter = VCommLiveDeepEPAdapter(
            self,
            buffer_id=buf_id,
            backend="v2_nccl_gin",
            lib=lib,
            group=getattr(self, "group", None),
            nccl_comm_handle=comm_h,
        )
        self._vcomm_adapter = adapter
        _LIVE_ADAPTERS.append(adapter)

    cls.__init__ = _vcomm_v2_init
    cls.vcomm_pause = lambda self: self._vcomm_adapter.pause()
    cls.vcomm_resume = lambda self: self._vcomm_adapter.resume()
    cls.vcomm_stats = lambda self: self._vcomm_adapter.get_stats()
    if not hasattr(cls, "pause"):
        cls.pause = cls.vcomm_pause
    if not hasattr(cls, "resume"):
        cls.resume = cls.vcomm_resume
    if not hasattr(cls, "is_paused"):
        cls.is_paused = property(lambda self: self._vcomm_adapter.is_paused)
    if hasattr(cls, "dispatch"):
        _orig_v2_disp = cls.dispatch
        if callable(_orig_v2_disp) and not getattr(_orig_v2_disp, "_vcomm_wrapped", False):
            def _vcomm_v2_dispatch(self: Any, *a: Any, **kw: Any) -> Any:
                ad = getattr(self, "_vcomm_adapter", None)
                if ad is not None and ad._local_paused_flag:
                    ad.resume()
                return _orig_v2_disp(self, *a, **kw)
            _vcomm_v2_dispatch._vcomm_wrapped = True  # type: ignore[attr-defined]
            cls.dispatch = _vcomm_v2_dispatch
    if hasattr(cls, "destroy"):
        _orig_v2_destroy = cls.destroy
        if not getattr(_orig_v2_destroy, "_vcomm_wrapped", False):
            def _vcomm_v2_destroy(self: Any, *a: Any, **kw: Any) -> Any:
                ad = getattr(self, "_vcomm_adapter", None)
                if ad is not None:
                    if ad.is_paused:
                        ad.resume()
                    if ad in _LIVE_ADAPTERS:
                        _LIVE_ADAPTERS.remove(ad)
                return _orig_v2_destroy(self, *a, **kw)
            _vcomm_v2_destroy._vcomm_wrapped = True  # type: ignore[attr-defined]
            cls.destroy = _vcomm_v2_destroy
    cls._vcomm_patched = True


def is_deepep_offload_enabled() -> bool:
    return os.environ.get("VCOMM_ENABLE_DEEPEP_OFFLOAD", "1").strip().lower() not in {"0", "false", "no", "off"}


def patch_deepep_module(deep_ep_module: Any = None) -> Dict[str, Any]:
    """Patch real `deep_ep` classes (`Buffer`, `ElasticBuffer`, `EPBuffer`, `BucketBuffer`) in-place."""
    if not is_deepep_offload_enabled():
        return {"patched_classes": [], "module_file": None}
    if deep_ep_module is None:
        deep_ep_module = sys.modules.get("deep_ep")
        if deep_ep_module is None:
            import deep_ep as deep_ep_module  # type: ignore

    lib = _bind_deepep_hook_symbols(_load_pg_hook_lib())
    patched: List[str] = []

    if hasattr(deep_ep_module, "Buffer"):
        _patch_v1_buffer_class(deep_ep_module.Buffer, lib)
        patched.append("Buffer(v1_nvshmem)")

    for v2_name in ("ElasticBuffer", "EPBuffer", "BucketBuffer"):
        if hasattr(deep_ep_module, v2_name):
            _patch_v2_buffer_class(getattr(deep_ep_module, v2_name), lib)
            patched.append(f"{v2_name}(v2_nccl_gin)")

    return {"patched_classes": patched, "module_file": getattr(deep_ep_module, "__file__", None)}


class _DeepEPImportHook(importlib.abc.MetaPathFinder):
    """Automatically patches `deep_ep` the moment SGLang / Megatron / slime imports it."""

    def __init__(self) -> None:
        self._patching = False

    def find_spec(self, fullname: str, path: Any, target: Any = None) -> None:
        if fullname == "deep_ep" and not self._patching and "deep_ep" in sys.modules:
            self._patching = True
            try:
                patch_deepep_module(sys.modules["deep_ep"])
            finally:
                self._patching = False
        return None


class _PostImportDictWatcher:
    installed = False


def enable_deepep_hook() -> Dict[str, Any]:
    """Enable automatic VComm virtualization for real `deep_ep` (works before OR after `import deep_ep`)."""
    import builtins

    if not is_deepep_offload_enabled():
        return {"patched_classes": [], "module_file": None}

    if "deep_ep" in sys.modules:
        res = patch_deepep_module(sys.modules["deep_ep"])
        if res["patched_classes"]:
            return res

    if not _PostImportDictWatcher.installed:
        import importlib

        orig_import = builtins.__import__
        orig_import_module = importlib.import_module
        in_hook = False

        def _maybe_patch_ep() -> None:
            nonlocal in_hook
            if in_hook or not is_deepep_offload_enabled():
                return
            ep_mod = sys.modules.get("deep_ep")
            if ep_mod is not None:
                for attr_name in ("Buffer", "ElasticBuffer", "EPBuffer", "BucketBuffer"):
                    cls_obj = getattr(ep_mod, attr_name, None)
                    if cls_obj is not None and not getattr(cls_obj, "_vcomm_patched", False):
                        in_hook = True
                        try:
                            patch_deepep_module(ep_mod)
                        finally:
                            in_hook = False
                        break

        def _wrapping_import(
            name: str,
            globals: Any = None,
            locals: Any = None,
            fromlist: Any = (),
            level: int = 0,
        ) -> Any:
            mod = orig_import(name, globals, locals, fromlist, level)
            _maybe_patch_ep()
            return mod

        def _wrapping_import_module(name: str, package: Optional[str] = None) -> Any:
            mod = orig_import_module(name, package)
            _maybe_patch_ep()
            return mod

        builtins.__import__ = _wrapping_import
        importlib.import_module = _wrapping_import_module
        _PostImportDictWatcher.installed = True

    return {"patched_classes": ["deferred_until_import"], "module_file": None}


def patch_deepep_buffer(deep_ep_module: Any = None) -> Any:
    """Backwards-compatible alias that patches real `deep_ep` classes AND exposes `VCommDeepEPBuffer`."""
    if deep_ep_module is not None or "deep_ep" in sys.modules:
        patch_deepep_module(deep_ep_module)
    else:
        enable_deepep_hook()
    return VCommDeepEPBuffer


# =========================================================================
# Standalone Low-Level VComm-SymmEP Buffer (`libvcomm_symm_ep.so`)
# =========================================================================


def _load_symm_ep_lib() -> ctypes.CDLL:
    candidates = []
    env_path = os.environ.get("VCOMM_SYMM_EP_LIB")
    if env_path:
        candidates.append(Path(env_path))
    pkg_dir = Path(__file__).resolve().parent
    candidates.append(pkg_dir / "lib" / "libvcomm_symm_ep.so")

    lib = None
    for path in candidates:
        if path.is_file():
            lib = ctypes.CDLL(str(path))
            break
    if lib is None:
        raise RuntimeError("libvcomm_symm_ep.so not found. Build it with `make -C python/vcomm`.")

    lib.vcomm_symm_ep_create.argtypes = [
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_uint64,
        ctypes.c_char_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_char_p,
    ]
    lib.vcomm_symm_ep_create.restype = ctypes.c_void_p
    lib.vcomm_symm_ep_get_base_ptr.argtypes = [ctypes.c_void_p]
    lib.vcomm_symm_ep_get_base_ptr.restype = ctypes.c_uint64
    lib.vcomm_symm_ep_get_size.argtypes = [ctypes.c_void_p]
    lib.vcomm_symm_ep_get_size.restype = ctypes.c_uint64
    lib.vcomm_symm_ep_get_rkey.argtypes = [ctypes.c_void_p]
    lib.vcomm_symm_ep_get_rkey.restype = ctypes.c_uint32
    lib.vcomm_symm_ep_get_peer_rkey.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.vcomm_symm_ep_get_peer_rkey.restype = ctypes.c_uint32
    lib.vcomm_symm_ep_get_peer_base.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.vcomm_symm_ep_get_peer_base.restype = ctypes.c_uint64
    lib.vcomm_symm_ep_is_paused.argtypes = [ctypes.c_void_p]
    lib.vcomm_symm_ep_is_paused.restype = ctypes.c_int
    lib.vcomm_symm_ep_pause.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
    ]
    lib.vcomm_symm_ep_pause.restype = ctypes.c_int
    lib.vcomm_symm_ep_resume.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
    ]
    lib.vcomm_symm_ep_resume.restype = ctypes.c_int
    lib.vcomm_symm_ep_rdma_write.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_uint64,
    ]
    lib.vcomm_symm_ep_rdma_write.restype = ctypes.c_int
    lib.vcomm_symm_ep_barrier.argtypes = [ctypes.c_void_p]
    lib.vcomm_symm_ep_barrier.restype = ctypes.c_int
    lib.vcomm_symm_ep_destroy.argtypes = [ctypes.c_void_p]
    lib.vcomm_symm_ep_destroy.restype = None
    return lib


class VCommDeepEPBuffer:
    """Standalone symmetric EP heap backed by `libvcomm_symm_ep.so`."""

    def __init__(
        self,
        rank: int,
        world_size: int,
        num_rdma_bytes: int,
        master_ip: str = "127.0.0.1",
        port: int = 29950,
        device_id: int = 0,
        gid_index: int = 3,
        ib_dev_name: Optional[str] = None,
    ) -> None:
        self._lib = _load_symm_ep_lib()
        self.rank = int(rank)
        self.world_size = int(world_size)
        self.device_id = int(device_id)
        ib_bytes = ib_dev_name.encode("utf-8") if ib_dev_name else b""
        self._handle = self._lib.vcomm_symm_ep_create(
            self.rank,
            self.world_size,
            self.device_id,
            ctypes.c_uint64(num_rdma_bytes),
            master_ip.encode("utf-8"),
            int(port),
            int(gid_index),
            ib_bytes,
        )
        if not self._handle:
            raise RuntimeError(
                f"vcomm_symm_ep_create failed (rank={rank}, world_size={world_size}, bytes={num_rdma_bytes})"
            )
        self._initial_base_ptr = self.base_ptr
        self._initial_rkey = self.rkey

    @property
    def base_ptr(self) -> int:
        return int(self._lib.vcomm_symm_ep_get_base_ptr(self._handle))

    @property
    def num_bytes(self) -> int:
        return int(self._lib.vcomm_symm_ep_get_size(self._handle))

    @property
    def rkey(self) -> int:
        return int(self._lib.vcomm_symm_ep_get_rkey(self._handle))

    @property
    def is_paused(self) -> bool:
        return bool(self._lib.vcomm_symm_ep_is_paused(self._handle))

    def peer_rkey(self, peer: int) -> int:
        return int(self._lib.vcomm_symm_ep_get_peer_rkey(self._handle, int(peer)))

    def peer_base_ptr(self, peer: int) -> int:
        return int(self._lib.vcomm_symm_ep_get_peer_base(self._handle, int(peer)))

    def as_tensor(self, shape: Tuple[int, ...], dtype: Any = None, byte_offset: int = 0) -> Any:
        import torch

        if dtype is None:
            dtype = torch.float32
        typemap = {
            torch.float32: ("<f4", 4, False),
            torch.float16: ("<f2", 2, False),
            torch.bfloat16: ("<u2", 2, True),
            torch.int32: ("<i4", 4, False),
            torch.int64: ("<i8", 8, False),
            torch.uint8: ("|u1", 1, False),
        }
        if dtype not in typemap:
            raise ValueError(f"Unsupported dtype {dtype} for zero-copy VCommDeepEPBuffer view")
        typestr, elem_bytes, need_bf16_view = typemap[dtype]
        numel = 1
        for d in shape:
            numel *= int(d)
        if byte_offset + numel * elem_bytes > self.num_bytes:
            raise ValueError("Requested tensor view exceeds symmetric heap bounds")
        view = _CudaArrayView(self.base_ptr + int(byte_offset), shape, typestr)
        tensor = torch.as_tensor(view, device=f"cuda:{self.device_id}")
        if need_bf16_view:
            tensor = tensor.view(torch.bfloat16)
        return tensor

    def pause(self) -> Dict[str, Any]:
        fence_us = ctypes.c_double(0.0)
        unmap_us = ctypes.c_double(0.0)
        t0 = time.perf_counter()
        rc = int(self._lib.vcomm_symm_ep_pause(self._handle, ctypes.byref(fence_us), ctypes.byref(unmap_us)))
        dt_ms = (time.perf_counter() - t0) * 1e3
        if rc != 0:
            raise RuntimeError(f"vcomm_symm_ep_pause failed (rc={rc})")
        return {
            "elapsed_ms": dt_ms,
            "fence_us": float(fence_us.value),
            "unmap_us": float(unmap_us.value),
            "reclaimed_bytes": self.num_bytes,
            "base_ptr": self.base_ptr,
            "rkey": self.rkey,
        }

    def resume(self) -> Dict[str, Any]:
        alloc_us = ctypes.c_double(0.0)
        dmabuf_us = ctypes.c_double(0.0)
        umr_us = ctypes.c_double(0.0)
        t0 = time.perf_counter()
        rc = int(
            self._lib.vcomm_symm_ep_resume(
                self._handle,
                ctypes.byref(alloc_us),
                ctypes.byref(dmabuf_us),
                ctypes.byref(umr_us),
            )
        )
        dt_ms = (time.perf_counter() - t0) * 1e3
        if rc != 0:
            raise RuntimeError(f"vcomm_symm_ep_resume failed (rc={rc})")
        rkey_after = self.rkey
        base_after = self.base_ptr
        return {
            "elapsed_ms": dt_ms,
            "alloc_us": float(alloc_us.value),
            "dmabuf_us": float(dmabuf_us.value),
            "umr_us": float(umr_us.value),
            "rkey": rkey_after,
            "rkey_invariant": (rkey_after == self._initial_rkey),
            "va_invariant": (base_after == self._initial_base_ptr),
            "global_rkey_sync_bytes": 0,
        }

    def rdma_write(self, peer: int, local_offset: int, remote_offset: int, nbytes: int) -> None:
        rc = int(
            self._lib.vcomm_symm_ep_rdma_write(
                self._handle,
                int(peer),
                ctypes.c_uint64(local_offset),
                ctypes.c_uint64(remote_offset),
                ctypes.c_uint64(nbytes),
            )
        )
        if rc != 0:
            raise RuntimeError(f"vcomm_symm_ep_rdma_write failed (rc={rc})")

    def barrier(self) -> None:
        rc = int(self._lib.vcomm_symm_ep_barrier(self._handle))
        if rc != 0:
            raise RuntimeError(f"vcomm_symm_ep_barrier failed (rc={rc})")

    def close(self) -> None:
        if getattr(self, "_handle", None):
            self._lib.vcomm_symm_ep_destroy(self._handle)
            self._handle = None

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass
