#!/usr/bin/env python3
"""Assert the three model registries agree, so a new model can never half-land again.

The `gpt-oss-120b` rollout failed on the cluster with:
    error: argument --model-name: invalid choice: 'gpt-oss-120b'
even though the profile existed, because the *node* was running an older checkout. The deeper
problem is that a model is declared in FOUR places and any one of them can silently lag:

  1. `WORKLOAD_PROFILES`                      benchmarks/h20_32gpu/eval_e2e_slime_32gpu.py
  2. `resolve_model_defaults()` case arms     scripts/h20_32gpu/h20_oneclick.sh
  3. the `MODEL_NAME` whitelist guard         scripts/h20_32gpu/h20_oneclick.sh + run_32gpu_all.sh
  4. the scale summary `model_specs` table    scripts/h20_32gpu/h20_oneclick.sh

This test fails loudly if they drift, and also fails if the shell `*)` arm ever silently answers
with another architecture instead of erroring.

Usage: python3 tests/test_model_registry_sync.py
"""

from __future__ import annotations

import importlib.util
import re
import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EVAL = ROOT / "benchmarks" / "h20_32gpu" / "eval_e2e_slime_32gpu.py"
ONECLICK = ROOT / "scripts" / "h20_32gpu" / "h20_oneclick.sh"
RUNALL = ROOT / "scripts" / "h20_32gpu" / "run_32gpu_all.sh"

failures: list[str] = []


def ok(msg: str) -> None:
    print(f"  [PASS] {msg}")


def bad(msg: str) -> None:
    print(f"  [FAIL] {msg}")
    failures.append(msg)


def install_stubs() -> None:
    """Minimal torch/ray surface so the eval module imports without a GPU."""
    class _P:
        def __init__(self, n=0, e=2):
            self._n, self._e = int(n), int(e)

        def numel(self):
            return self._n

        def element_size(self):
            return self._e

    class _M:
        def __init__(self, *a, **k):
            object.__setattr__(self, "_parameters", {})
            object.__setattr__(self, "_modules", {})

        def __setattr__(self, n, v):
            if isinstance(v, _P):
                self._parameters[n] = v
            object.__setattr__(self, n, v)

        def __getattr__(self, n):
            if n in self.__dict__.get("_parameters", {}):
                return self._parameters[n]
            raise AttributeError(n)

        def parameters(self):
            return iter(self._parameters.values())

    torch = types.ModuleType("torch")
    torch.Tensor = object
    torch.bfloat16 = torch.float32 = torch.uint8 = torch.float64 = object()
    torch.autograd = types.SimpleNamespace(Function=type("F", (), {"apply": staticmethod(lambda *a: None)}))
    torch.cuda = types.SimpleNamespace(
        set_device=lambda *a: None, current_device=lambda: 0,
        mem_get_info=lambda: (0, 0), synchronize=lambda: None,
    )
    torch.distributed = types.ModuleType("torch.distributed")
    torch.distributed.ReduceOp = types.SimpleNamespace(MIN="min")
    torch.distributed.new_group = lambda *a, **k: None
    torch.nn = types.ModuleType("torch.nn")
    torch.nn.Module = _M
    torch.nn.ModuleList = list
    torch.nn.Parameter = _P
    torch.nn.RMSNorm = torch.nn.Linear = torch.nn.Conv1d = _M
    torch.nn.functional = types.SimpleNamespace(silu=lambda x: x, softplus=lambda x: x)
    torch.optim = types.SimpleNamespace(AdamW=_M)
    torch.utils = types.ModuleType("torch.utils")
    torch.utils.checkpoint = types.SimpleNamespace(checkpoint=lambda *a, **k: None)
    for name, mod in {
        "torch": torch, "torch.distributed": torch.distributed, "torch.nn": torch.nn,
        "torch.nn.functional": torch.nn.functional, "torch.optim": torch.optim,
        "torch.utils": torch.utils, "torch.utils.checkpoint": torch.utils.checkpoint,
    }.items():
        sys.modules[name] = mod
    ray = types.ModuleType("ray")
    ray.remote = lambda *a, **k: (lambda c: c)
    sys.modules["ray"] = ray
    sys.modules["ray.util"] = types.ModuleType("ray.util")
    sys.modules["ray.util.placement_group"] = types.SimpleNamespace(
        placement_group=lambda *a, **k: None, remove_placement_group=lambda *a, **k: None
    )


def load_profiles() -> dict:
    install_stubs()
    spec = importlib.util.spec_from_file_location("_eval_under_test", EVAL)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod.WORKLOAD_PROFILES


def shell_case_arms(text: str, fn_name: str) -> set[str]:
    """Extract the `case` arm labels of a function (8-space indented `Name)` lines)."""
    start = text.index(f"{fn_name}() {{")
    body = text[start:]
    body = body[: body.index("\n    }")]
    return set(re.findall(r"^\s{8}([A-Za-z0-9._\-]+)\)\s*$", body, re.M))


def whitelist_names(text: str) -> set[str]:
    m = re.search(r"case \"\$\{VCOMM_MODEL_NAME.*?in\n\s*([A-Za-z0-9._\-|]+)\)", text, re.S)
    if not m:
        return set()
    return {t.strip() for t in m.group(1).split("|") if t.strip()}


def summary_names(text: str) -> set[str]:
    return set(re.findall(r'^\s*\("([A-Za-z0-9._\-]+)",\s*"[a-z0-9_]+",\s*"', text, re.M))


def main() -> int:
    profiles = load_profiles()
    py_names = set(profiles)
    oneclick = ONECLICK.read_text(encoding="utf-8")
    runall = RUNALL.read_text(encoding="utf-8")

    print(f"== profiles in eval_e2e_slime_32gpu.py: {len(py_names)} ==")

    arms = shell_case_arms(oneclick, "resolve_model_defaults")
    missing = py_names - arms
    extra = arms - py_names
    if missing:
        bad(f"resolve_model_defaults 缺少分支: {sorted(missing)}")
    if extra:
        bad(f"resolve_model_defaults 有多余分支: {sorted(extra)}")
    if not missing and not extra:
        ok("resolve_model_defaults 与 WORKLOAD_PROFILES 完全一致")

    wl = whitelist_names(oneclick)
    if py_names - wl:
        bad(f"h20_oneclick.sh MODEL_NAME 白名单缺少: {sorted(py_names - wl)}")
    else:
        ok("h20_oneclick.sh 白名单覆盖全部 profile")
    wl2 = whitelist_names(runall)
    if py_names - wl2:
        bad(f"run_32gpu_all.sh MODEL_NAME 白名单缺少: {sorted(py_names - wl2)}")
    else:
        ok("run_32gpu_all.sh 白名单覆盖全部 profile")

    summ = summary_names(oneclick)
    if py_names - summ:
        bad(f"scale 汇总表 model_specs 缺少: {sorted(py_names - summ)}")
    elif summ - py_names:
        bad(f"scale 汇总表引用了不存在的模型: {sorted(summ - py_names)}")
    else:
        ok("scale 汇总表覆盖全部 profile")

    # The `*)` arm must never answer with a real architecture again.
    start = oneclick.index("resolve_model_defaults() {")
    body = oneclick[start : oneclick.index("\n    }", start)]
    default_arm = body[body.rindex("*)") :] if "*)" in body else ""
    if 'echo "ERR|unknown|${m}"' in default_arm and "return 1" in default_arm:
        ok("未识别模型名走 ERR 分支（不再静默冒充 122B）")
    else:
        bad("resolve_model_defaults 的 *) 分支仍会静默返回某个真实架构")

    # Every profile must be launchable through the CLI choices (i.e. really in the dict).
    for name in sorted(py_names):
        p = profiles[name]
        # dense control profiles legitimately omit total_params_b (derived from shapes instead)
        for key in ("num_layers", "hidden_size"):
            if key not in p:
                bad(f"{name} 缺少必要字段 {key}")

    print()
    if failures:
        print(f"{len(failures)} 项不一致 —— 新模型必须在 4 处同时登记。")
        return 1
    print("全部一致：4 处模型登记与兜底行为均正确。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
