"""D-state-safe `psutil` guard for Linux multi-GPU clusters (H20/RDMA/Ray).

Why this exists:
  On Linux hosts where any process or sub-thread is stuck in kernel
  uninterruptible sleep (`D` state) while holding `mm->mmap_lock` (e.g. a
  previously wedged CUDA/RDMA/NVFS task), reading `/proc/<pid>/cmdline`,
  `/proc/<pid>/environ`, `/proc/<pid>/maps`, or `/proc/<pid>/smaps*` blocks
  permanently in `TASK_UNINTERRUPTIBLE` (unkillable even by `SIGKILL` or
  `timeout -k 2 5`).

  `ray stop --force`, `ray/_private/services.py`, `memory_monitor.py`, and
  `dashboard_agent.py` all call `psutil.process_iter(["name", "cmdline"])`.
  This module lazily hooks `psutil` (both system `psutil` and Ray's bundled
  `ray/thirdparty_files/psutil`) so that `/proc/<pid>/stat` and
  `/proc/<pid>/task/*/stat` (pure `task_struct`, lockless, never acquires
  `mm->mmap_lock`) are checked before any `mmap_lock`-taking `/proc` read.

Disable via environment variable:
  VCOMM_DSTATE_SAFE_PSUTIL=0
"""

from __future__ import annotations

import builtins
import importlib
import os
import sys
import time

_INSTALLED = False
_CACHE_TTL_S = 10.0
_RECHECK_DELAY_S = 0.04
# pid -> (starttime_token, expire_monotonic)
_WEDGED_CACHE: dict[int, tuple[bytes, float]] = {}


def _read_stat_state_and_start(stat_path: str) -> tuple[bytes, bytes]:
    """Read (state_byte, starttime_token) from a Linux /proc/.../stat file.

    Never acquires mm->mmap_lock in the Linux kernel.
    """
    try:
        with open(stat_path, "rb") as f:
            data = f.read()
        idx = data.rfind(b")")
        if idx == -1:
            return b"", b""
        fields = data[idx + 1 :].split()
        if len(fields) < 20:
            return (fields[0][:1] if fields else b""), b""
        # After '(comm)': fields[0]=state, fields[19]=starttime (field 22 overall)
        return fields[0][:1], fields[19]
    except OSError:
        return b"", b""


def _has_d_state_thread_now(pid: int) -> tuple[bool, bytes]:
    """Return (any_thread_in_D_state, starttime_token) without touching mmap_lock."""
    state, start = _read_stat_state_and_start(f"/proc/{pid}/stat")
    if not state:
        return False, b""
    if state == b"D":
        return True, start
    # Also check sub-threads: a background thread in D-state can hold mm->mmap_lock
    # even while the main thread (TGID) is in S-state!
    task_dir = f"/proc/{pid}/task"
    try:
        tids = os.listdir(task_dir)
    except OSError:
        return False, start
    pid_str = str(pid)
    for tid in tids:
        if tid == pid_str:
            continue
        t_state, _ = _read_stat_state_and_start(f"{task_dir}/{tid}/stat")
        if t_state == b"D":
            return True, start
    return False, start


def _refresh_wedged_pids_batch() -> set[int]:
    """Scan all /proc/<pid> in one batch (at most one 40ms recheck total)."""
    now = time.monotonic()
    my_pid = os.getpid()
    wedged: set[int] = set()
    candidates: list[tuple[int, bytes]] = []

    try:
        entries = os.listdir("/proc")
    except OSError:
        return wedged

    for ent in entries:
        if not ent.isdigit():
            continue
        pid = int(ent)
        if pid == my_pid:
            continue
        cached = _WEDGED_CACHE.get(pid)
        if cached is not None and cached[1] > now:
            _, cur_start = _read_stat_state_and_start(f"/proc/{pid}/stat")
            if cur_start and cur_start == cached[0]:
                wedged.add(pid)
                continue
            _WEDGED_CACHE.pop(pid, None)
        is_d, start = _has_d_state_thread_now(pid)
        if is_d:
            candidates.append((pid, start))

    if candidates:
        # Single batch recheck distinguishes wedged D-state from transient <40ms I/O
        time.sleep(_RECHECK_DELAY_S)
        exp = time.monotonic() + _CACHE_TTL_S
        for pid, start in candidates:
            is_d2, start2 = _has_d_state_thread_now(pid)
            if is_d2 and (not start or start2 == start):
                _WEDGED_CACHE[pid] = (start2 or start, exp)
                wedged.add(pid)

    return wedged


def is_pid_wedged_in_d_state(pid: int) -> bool:
    """Return True if `pid` (or any of its threads) is persistently in D-state."""
    if pid <= 0 or pid == os.getpid():
        return False
    now = time.monotonic()
    cached = _WEDGED_CACHE.get(pid)
    if cached is not None and cached[1] > now:
        _, cur_start = _read_stat_state_and_start(f"/proc/{pid}/stat")
        if cur_start and cur_start == cached[0]:
            return True
        _WEDGED_CACHE.pop(pid, None)

    is_d, start = _has_d_state_thread_now(pid)
    if not is_d:
        return False
    time.sleep(_RECHECK_DELAY_S)
    is_d2, start2 = _has_d_state_thread_now(pid)
    if is_d2 and (not start or start2 == start):
        _WEDGED_CACHE[pid] = (start2 or start, time.monotonic() + _CACHE_TTL_S)
        return True
    return False


def _patch_psutil_module(psutil_mod) -> None:
    if getattr(psutil_mod, "_vcomm_dstate_patched", False):
        return
    proc_cls = getattr(psutil_mod, "Process", None)
    if proc_cls is None:
        # Module still mid-initialization; wait until Process is bound.
        return

    orig_cmdline = getattr(proc_cls, "cmdline", None)
    if callable(orig_cmdline):
        def _safe_cmdline(self):
            if is_pid_wedged_in_d_state(self.pid):
                return []
            return orig_cmdline(self)
        proc_cls.cmdline = _safe_cmdline

    orig_environ = getattr(proc_cls, "environ", None)
    if callable(orig_environ):
        def _safe_environ(self):
            if is_pid_wedged_in_d_state(self.pid):
                return {}
            return orig_environ(self)
        proc_cls.environ = _safe_environ

    orig_memory_maps = getattr(proc_cls, "memory_maps", None)
    if callable(orig_memory_maps):
        def _safe_memory_maps(self, *args, **kwargs):
            if is_pid_wedged_in_d_state(self.pid):
                return []
            return orig_memory_maps(self, *args, **kwargs)
        proc_cls.memory_maps = _safe_memory_maps

    orig_memory_full_info = getattr(proc_cls, "memory_full_info", None)
    if callable(orig_memory_full_info):
        def _safe_memory_full_info(self):
            if is_pid_wedged_in_d_state(self.pid):
                access_denied = getattr(psutil_mod, "AccessDenied", PermissionError)
                raise access_denied(self.pid)
            return orig_memory_full_info(self)
        proc_cls.memory_full_info = _safe_memory_full_info

    orig_cwd = getattr(proc_cls, "cwd", None)
    if callable(orig_cwd):
        def _safe_cwd(self):
            if is_pid_wedged_in_d_state(self.pid):
                return ""
            return orig_cwd(self)
        proc_cls.cwd = _safe_cwd

    orig_exe = getattr(proc_cls, "exe", None)
    if callable(orig_exe):
        def _safe_exe(self):
            if is_pid_wedged_in_d_state(self.pid):
                return ""
            return orig_exe(self)
        proc_cls.exe = _safe_exe

    orig_process_iter = getattr(psutil_mod, "process_iter", None)
    if callable(orig_process_iter):
        def _safe_process_iter(*args, **kwargs):
            wedged = _refresh_wedged_pids_batch()
            for proc in orig_process_iter(*args, **kwargs):
                if proc.pid in wedged:
                    continue
                yield proc
        psutil_mod.process_iter = _safe_process_iter

    psutil_mod._vcomm_dstate_patched = True


def _maybe_patch_loaded_psutil() -> None:
    mod = sys.modules.get("psutil")
    if mod is not None and not getattr(mod, "_vcomm_dstate_patched", False):
        try:
            _patch_psutil_module(mod)
        except Exception:
            pass


def install(force: bool = False) -> None:
    """Install lazy D-state-safe psutil guard (idempotent, <0.2ms overhead)."""
    global _INSTALLED
    if _INSTALLED and not force:
        _maybe_patch_loaded_psutil()
        return
    if not force:
        if not sys.platform.startswith("linux"):
            return
        if os.environ.get("VCOMM_DSTATE_SAFE_PSUTIL", "1") == "0":
            return

    _maybe_patch_loaded_psutil()

    if not getattr(builtins.__import__, "_vcomm_dstate_import_wrapped", False):
        orig_import = builtins.__import__

        def _wrapped_import(name, globals=None, locals=None, fromlist=(), level=0):
            mod = orig_import(name, globals, locals, fromlist, level)
            if name == "psutil" or (level == 0 and (name.startswith("psutil.") or name == "ray")):
                _maybe_patch_loaded_psutil()
            return mod

        _wrapped_import._vcomm_dstate_import_wrapped = True
        builtins.__import__ = _wrapped_import

    if not getattr(importlib.import_module, "_vcomm_dstate_im_wrapped", False):
        orig_im = importlib.import_module

        def _wrapped_im(name, package=None):
            mod = orig_im(name, package)
            if name == "psutil" or name.startswith("psutil.") or name == "ray":
                _maybe_patch_loaded_psutil()
            return mod

        _wrapped_im._vcomm_dstate_im_wrapped = True
        importlib.import_module = _wrapped_im

    _INSTALLED = True
