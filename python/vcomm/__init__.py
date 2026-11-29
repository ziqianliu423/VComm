"""VComm: Zero-Recapture, Invariant-RKey Communication Memory Virtualization for PyTorch, DeepEP, veRL, and slime."""

from .nccl_hook import (
    VCommProcessGroupHook,
    monkey_patch_torch_distributed,
    resume_process_groups,
    suspend_process_groups,
)
from .deepep_hook import VCommDeepEPBuffer, patch_deepep_buffer
from .rl_lifecycle import (
    SlimeEngineHookMixin,
    VCommColocatedManager,
    VerlActorHookMixin,
    inject_slime_env_vars,
)

__all__ = [
    "VCommProcessGroupHook",
    "VCommDeepEPBuffer",
    "VCommColocatedManager",
    "VerlActorHookMixin",
    "SlimeEngineHookMixin",
    "inject_slime_env_vars",
    "monkey_patch_torch_distributed",
    "suspend_process_groups",
    "resume_process_groups",
    "patch_deepep_buffer",
]
