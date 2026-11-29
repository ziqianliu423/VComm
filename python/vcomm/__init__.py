"""VComm: Zero-Recapture, Invariant-RKey Communication Memory Virtualization for PyTorch, DeepEP, veRL, and slime."""

from .nccl_hook import (
    VCommProcessGroupHook,
    monkey_patch_torch_distributed,
    resume_process_groups,
    suspend_process_groups,
)
from .deepep_hook import (
    VCommDeepEPBuffer,
    VCommLiveDeepEPAdapter,
    enable_deepep_hook,
    get_live_deepep_adapters,
    patch_deepep_buffer,
    patch_deepep_module,
)
from .rl_lifecycle import (
    SlimeEngineHookMixin,
    VCommColocatedManager,
    VerlActorHookMixin,
    inject_slime_env_vars,
)

__all__ = [
    "VCommProcessGroupHook",
    "VCommDeepEPBuffer",
    "VCommLiveDeepEPAdapter",
    "VCommColocatedManager",
    "VerlActorHookMixin",
    "SlimeEngineHookMixin",
    "inject_slime_env_vars",
    "monkey_patch_torch_distributed",
    "suspend_process_groups",
    "resume_process_groups",
    "enable_deepep_hook",
    "patch_deepep_module",
    "patch_deepep_buffer",
    "get_live_deepep_adapters",
]
