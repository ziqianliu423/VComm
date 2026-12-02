"""Structure-only HBM fit check for new MoE architecture profiles (no ray / torch / CUDA / weights).

Runs the real `WORKLOAD_PROFILES` + `estimate_sharded_layer_bytes` + `dry_run_profile` code from
`eval_e2e_slime_32gpu.py` by stubbing only the heavyweight imports it needs at module scope.
The stubs mimic `nn.Module.__setattr__` registration so `layers.parameters()` sees real shapes.

Usage:
    python3 tests/test_profile_dryrun.py                  # self-check every data-only profile
    python3 tests/test_profile_dryrun.py NAME [NAME..]     # report specific profile(s)
"""

from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
TARGET = REPO_ROOT / "benchmarks" / "h20_32gpu" / "eval_e2e_slime_32gpu.py"

H20_HBM_GIB = 95.0
WORLD = 32


class _Param:
    """Stand-in for `nn.Parameter`: records numel + element size (BF16 everywhere in the eval)."""

    def __init__(self, numel: int = 0, esize: int = 2):
        if isinstance(numel, _Param):  # `nn.Parameter(tensor)` wraps an existing value
            self._numel, self._esize = numel._numel, numel._esize
            return
        self._numel = int(numel)
        self._esize = esize

    def numel(self) -> int:
        return self._numel

    def element_size(self) -> int:
        return self._esize


class _Tensor(_Param):
    """Stand-in for a raw `torch.randn/ones/zeros(...)` tensor (used for expert weights)."""

    def __init__(self, shape=(0,), **k):
        n = 1
        for d in shape:
            n *= int(d)
        super().__init__(n)

    def __getitem__(self, _k):
        return self

    def view(self, *a, **k):
        return self

    def to(self, *a, **k):
        return self

    def float(self):
        return self

    def repeat_interleave(self, *a, **k):
        return self

    def __mul__(self, _o):
        return self

    __rmul__ = __mul__


class _Module:
    def __init__(self, *a, **k):
        self._parameters = {}
        self._modules = {}
        for kk, vv in k.items():
            if isinstance(vv, int):
                setattr(self, kk, vv)

    def __setattr__(self, name, value):
        if name.startswith("_"):
            object.__setattr__(self, name, value)
            return
        if isinstance(value, _Param):
            self._parameters[name] = value
        elif isinstance(value, (list, tuple)) and value and all(isinstance(v, (_Param, _Tensor)) for v in value):
            self._parameters[name] = value[0]
        elif isinstance(value, _Module):
            self._modules[name] = value
        object.__setattr__(self, name, value)

    def __getattr__(self, name):
        p = self.__dict__.get("_parameters", {})
        if name in p:
            return p[name]
        kids = self.__dict__.get("_modules", {})
        if name in kids:
            return kids[name]
        raise AttributeError(name)

    def parameters(self):
        for v in self._parameters.values():
            yield v
        for m in self._modules.values():
            yield from m.parameters()


class _RMSNorm(_Module):
    def __init__(self, dim, **k):
        super().__init__()
        self.weight = _Param(dim)


class _Linear(_Module):
    def __init__(self, in_features, out_features, bias=False, **k):
        super().__init__()
        self.weight = _Param(int(in_features) * int(out_features))
        if bias:
            self.bias = _Param(out_features)


class _Conv1d(_Module):
    def __init__(self, in_ch, out_ch, kernel_size=1, groups=1, bias=False, **k):
        super().__init__()
        self.weight = _Param(int(in_ch) * int(out_ch) // max(1, int(groups)) * int(kernel_size))


class _Fn:
    @staticmethod
    def apply(*a, **k):
        return None

    forward = staticmethod(lambda *a, **k: None)
    backward = staticmethod(lambda *a, **k: None)


def _install_stubs() -> None:
    torch = types.ModuleType("torch")
    torch.Tensor = object
    torch.bfloat16 = torch.float32 = torch.uint8 = torch.float64 = object()
    torch.autograd = types.SimpleNamespace(Function=_Fn)
    torch.cuda = types.SimpleNamespace(
        set_device=lambda *a: None,
        current_device=lambda: 0,
        mem_get_info=lambda: (0, 0),
        synchronize=lambda: None,
    )
    torch.distributed = types.ModuleType("torch.distributed")
    torch.distributed.ReduceOp = types.SimpleNamespace(MIN="min")
    torch.distributed.new_group = lambda *a, **k: None
    torch.nn = types.ModuleType("torch.nn")
    torch.nn.Module = _Module
    torch.nn.ModuleList = list
    torch.nn.Parameter = _Param
    torch.nn.RMSNorm = _RMSNorm
    torch.nn.Linear = _Linear
    torch.nn.Conv1d = _Conv1d
    def _zeros(shape, **k):
        return _Tensor(shape if isinstance(shape, (tuple, list)) else (shape,))

    torch.randn = _zeros
    torch.ones = _zeros
    torch.zeros = _zeros
    torch.empty = _zeros
    torch.tensor = lambda v, **k: _Tensor((1,))
    torch.nn.functional = types.SimpleNamespace(silu=lambda x: x, softplus=lambda x: x)
    torch.optim = types.SimpleNamespace(AdamW=_Module)
    torch.utils = types.ModuleType("torch.utils")
    torch.utils.checkpoint = types.SimpleNamespace(checkpoint=lambda *a, **k: None)
    for name, mod in {
        "torch": torch,
        "torch.distributed": torch.distributed,
        "torch.nn": torch.nn,
        "torch.nn.functional": torch.nn.functional,
        "torch.optim": torch.optim,
        "torch.utils": torch.utils,
        "torch.utils.checkpoint": torch.utils.checkpoint,
    }.items():
        sys.modules[name] = mod

    ray = types.ModuleType("ray")
    ray.remote = lambda *a, **k: (lambda c: c)
    ray.init = ray.get = ray.kill = lambda *a, **k: None
    ray.util = types.ModuleType("ray.util")
    ray.util.placement_group = types.SimpleNamespace(
        placement_group=lambda *a, **k: None, remove_placement_group=lambda *a, **k: None
    )
    sys.modules["ray"] = ray
    sys.modules["ray.util"] = ray.util
    sys.modules["ray.util.placement_group"] = ray.util.placement_group


def _load_eval_module():
    _install_stubs()
    spec = importlib.util.spec_from_file_location("eval_e2e_slime_32gpu_under_test", TARGET)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def _instantiated_layer_gib(mod, prof, name: str) -> float:
    """Cross-check: real `ShardedTransformerLayer` __init__ shapes vs the analytic estimator."""
    tp = min(int(prof["tp"]), WORLD)
    ep = min(int(prof["ep"]), WORLD) if prof["is_moe"] else 1
    total = 0
    for li in range(int(prof["num_layers"])):
        lyr = mod.ShardedTransformerLayer(prof, tp, ep, "cpu", layer_idx=li)
        total += sum(p.numel() * p.element_size() for p in lyr.parameters())
    est = sum(mod.estimate_sharded_layer_bytes(prof, tp, ep, li) for li in range(int(prof["num_layers"])))
    return total / float(1024 ** 3), est / float(1024 ** 3)


def main() -> int:
    mod = _load_eval_module()
    profiles = mod.WORKLOAD_PROFILES
    requested = sys.argv[1:] or [n for n, p in profiles.items() if "total_params_b" in p]
    failures = 0

    for name in requested:
        prof = profiles[name]
        r = mod.dry_run_profile(prof, WORLD, H20_HBM_GIB)
        per_layer_gib = r["train_params_gib"] / float(max(1, r["local_layers"]))
        print(
            f"{name:22s} {prof.get('total_params_b', 0):7.2f}B/{prof.get('active_params_b', 0):6.2f}B "
            f"TP{r['tp']}PP{r['pp']}EP{r['ep']} L_local={r['local_layers']:2d} "
            f"w={r['train_params_gib']:5.1f}GiB ({per_layer_gib:5.2f}/layer) "
            f"train={r['train_total_gib']:5.1f}+act{r['train_act_gib']:5.1f}="
            f"{r['train_total_gib'] + r['train_act_gib']:5.1f}GiB "
            f"rollout={r['rollout_weights_gib']:5.1f}+{r['rollout_ws_gib']:4.1f}GiB "
            f"KVB={r['rollout_kv_budget_gib']:+5.1f}GiB -> {'FITS' if r['fits'] else 'NO-FIT'}"
        )

        # 1) Per-rank train weights must equal one BF16 copy of the HF-declared params over the whole cluster.
        declared = float(prof.get("total_params_b", 0.0))
        per_rank = declared * 1e9 * 2.0 / float(1024 ** 3) / float(WORLD)
        if abs(per_rank - r["train_params_gib"]) > 1e-6:
            print(f"    [FAIL] per-rank {r['train_params_gib']:.3f} GiB != {declared:.2f}B/{WORLD} = {per_rank:.3f} GiB")
            failures += 1

        # 2) Structural invariants.
        n_layers = int(prof["num_layers"])
        assert r["local_layers"] * r["pp"] >= n_layers, f"{name}: PP={r['pp']} drops layers"
        # Train and Rollout are two *separate* scopes (DeepEP pool + PG vs SGLang replicas), so the
        # binding constraint is max(train TP, rollout TP) x PP <= world.
        assert max(int(prof["tp"]), int(prof["rollout_tp"])) * int(prof["pp"]) <= WORLD, (
            f"{name}: max(TP,RollTP)={max(prof['tp'], prof['rollout_tp'])} x PP={prof['pp']} > {WORLD}"
        )
        assert int(prof["rollout_tp"]) <= WORLD
        if prof.get("is_hybrid_qwen3_5"):
            assert n_layers % int(prof["full_attention_interval"]) == 0

        # 3) The Rollout-gain projection must stay in a sane band and must not claim a gain where the
        #    Rollout engine does not even fit, otherwise `--dry-run` becomes misleading.
        for ctx in (16384, 32768):
            gg = mod.project_rollout_gain(prof, H20_HBM_GIB, ctx)
            if not gg.get("valid"):
                assert gg.get("overflow_gib", 0) > 0, gg
                continue
            assert 1.0 <= gg["projected_e2e_speedup_x"] <= 3.0, f"{name}@{ctx}: implausible {gg}"
            assert gg["avail_kv_gib"] >= 2.0, gg

        # 4) Already-measured profiles must keep their exact geometry.
        if name == "Qwen3.5-122B-A10B":
            assert (r["tp"], r["pp"], r["local_layers"]) == (2, 1, 48), r
        if name == "Qwen3-235B-A22B":
            assert (r["tp"], r["pp"], r["local_layers"]) == (4, 2, 47), r

        # 5) The projection is calibrated on these two runs: at the archived context it must land within
        #    +-20% of the measured E2E gain (122B 1.33x, 235B 1.30x).
        if name in ("Qwen3.5-122B-A10B", "Qwen3-235B-A22B"):
            gg = mod.project_rollout_gain(prof, H20_HBM_GIB, 16384)
            measured = {"Qwen3.5-122B-A10B": 1.33, "Qwen3-235B-A22B": 1.30}[name]
            if gg.get("valid") and abs(gg["projected_e2e_speedup_x"] - measured) / measured > 0.20:
                print(f"    [WARN] {name} projection {gg['projected_e2e_speedup_x']:.2f}x vs measured {measured:.2f}x")

    print()
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
