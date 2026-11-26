"""DeepEP Symmetric EP Buffer adapter backed by VComm-SymmEP ConnectX-7 Indirect MKey + CUDA VMM."""

from __future__ import annotations

import ctypes
import os
import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple


class _CudaArrayView:
    """Zero-copy __cuda_array_interface__ view over an invariant CUDA VMM base pointer."""

    def __init__(self, ptr: int, shape: Tuple[int, ...], typestr: str) -> None:
        self.__cuda_array_interface__ = {
            "shape": tuple(int(d) for d in shape),
            "typestr": typestr,
            "data": (int(ptr), False),
            "version": 3,
        }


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
        raise RuntimeError(
            "libvcomm_symm_ep.so not found. Build it with `make -C python/vcomm`."
        )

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
    """Drop-in DeepEP Buffer backed by VComm-SymmEP ConnectX-7 Indirect MKey + CUDA VMM.

    Replaces DeepEP's native NVSHMEM/IBGDA static MR registration with a virtualized
    symmetric GPU heap whose virtual base (`base_ptr`) and remote key (`rkey`) remain
    100% invariant across HBM offload (`pause()`) and reload (`resume()`).
    """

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
        """Expose a zero-copy PyTorch CUDA Tensor backed directly by the invariant symmetric VA."""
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
        """Fence Indirect MKey via Local_Inv (~1.5 us), dereg leaf MR, release 100% physical HBM."""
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
        """Re-map fresh HBM onto invariant VA and locally UMR-rebind Indirect MKey (0 global sync)."""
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
        """Issue one-sided ConnectX-7 RDMA WRITE using peer's invariant pre-pause RKey."""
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
            raise RuntimeError(f"vcomm_symm_ep_rdma_write to peer {peer} failed (rc={rc})")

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


def patch_deepep_buffer(deepep_buf: Any, vcomm_ep: VCommDeepEPBuffer) -> Any:
    """Attach VComm-SymmEP pause/resume lifecycle methods onto an existing DeepEP Buffer object."""
    deepep_buf._vcomm_ep = vcomm_ep
    deepep_buf.vcomm_pause = vcomm_ep.pause
    deepep_buf.vcomm_resume = vcomm_ep.resume
    return deepep_buf
