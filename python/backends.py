"""Vendor and device backend abstraction.

The harness is device-agnostic; everything platform-specific lives behind
this module.  The supported target platforms are NVIDIA Hopper (`nvidia`),
PPU ZW810E (upstream key `thead`), MTT S5000 (`mthreads`), MetaX C550
(`metax`) and HCU BW1000 (`hygon`).  It mirrors how FlagGems /
FlagGems-vllm pick a vendor and how FlagTree's drivers expose a device:

- detection: environment override (GEMS_VENDOR, FLAGGEMS_VENDOR, GEMS_BACKEND,
  FLAGGEMS_BACKEND, DNN_VENDOR, PPU_SDK, FLAGTREE_BACKEND), then torch device
  attributes (torch.musa, torch.__hcu_version__, torch.version.maca,
  torch.version.hip and torch.cuda's device name), then the vendor's device
  query command (nvidia-smi, ppu-smi, mthreads-gmi, mx-smi, hy-smi).  The
  result is the same vendor name FlagGems uses (`flag_gems.vendor_name`);
- torch device API: `torch.cuda` for NVIDIA, MetaX, PPU and Hygon;
  `torch.musa` for MTT (the same `torch.<device_name>` FlagGems resolves
  through `runtime.torch_device_fn`);
- visible devices: each vendor has its own environment variables
  (CUDA_VISIBLE_DEVICES, MACA_VISIBLE_DEVICES, MUSA_VISIBLE_DEVICES,
  HIP_VISIBLE_DEVICES), read for sharding and set for pinning;
- graph capture: a backend supports it when its device API exposes both
  `graph` and a graph class (`CUDAGraph`, `MUSAGraph`).  Without it, the
  timing plugin keeps the backend-aware `triton.testing.do_bench`.

`cpu` is only the device-free fallback for tests and hosts without an
accelerator; it is not a target platform.  Importing this module never imports
torch.
"""

from __future__ import annotations

import os
import shlex
import shutil
import subprocess
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Tuple


@dataclass(frozen=True)
class VendorSpec:
    vendor: str
    device_type: str                 # torch device API attribute: torch.<device_type>
    visible_envs: Tuple[str, ...]    # read in this order, all set when pinning
    query_cmd: str = ""              # e.g. "nvidia-smi", "ppu-smi"
    torch_attr: Optional[str] = None # quick attribute on torch / torch_vendor
    triton_targets: Tuple[str, ...] = ()  # target.backend values of the FlagTree backend
    platform: str = ""               # canonical platform/model label for docs and logs


# Device names, query commands, visibility variables and FlagTree target names
# follow FlagGems / FlagGems-vllm's VendorDescriptor (runtime/backend/_<vendor>),
# FlagGems' tools/run_tests.py vendor_env_map and FlagTree's third_party backends.
SPECS: Dict[str, VendorSpec] = {
    "nvidia": VendorSpec("nvidia", "cuda", ("CUDA_VISIBLE_DEVICES",), "nvidia-smi",
                         triton_targets=("cuda",), platform="NVIDIA Hopper"),
    "thead": VendorSpec("thead", "cuda", ("CUDA_VISIBLE_DEVICES",), "ppu-smi",
                        triton_targets=("ppu",), platform="PPU ZW810E"),
    "mthreads": VendorSpec("mthreads", "musa", ("MUSA_VISIBLE_DEVICES",), "mthreads-gmi",
                           torch_attr="musa", triton_targets=("musa",), platform="MTT S5000"),
    "metax": VendorSpec("metax", "cuda", ("MACA_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES"),
                        "mx-smi", triton_targets=("maca",), platform="MetaX C550"),
    "hygon": VendorSpec("hygon", "cuda", ("HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES"),
                        "hy-smi", torch_attr="__hcu_version__", triton_targets=("hip",),
                        platform="HCU BW1000"),
}

# Device-free fallback when no target accelerator is present (unit tests, CI).
CPU_SPEC = VendorSpec("cpu", "cpu", (), "", platform="CPU")

# FlagGems' documented vendor override variables, in its order.
VENDOR_ENV_KEYS = ("GEMS_VENDOR", "FLAGGEMS_VENDOR", "GEMS_BACKEND", "FLAGGEMS_BACKEND", "DNN_VENDOR")

_ALIASES = {
    "cuda": "nvidia", "ppu": "thead", "musa": "mthreads", "maca": "metax",
    "hip": "hygon", "hcu": "hygon",
}

ALL_VISIBLE_ENVS: Tuple[str, ...] = tuple(dict.fromkeys(
    env for spec in SPECS.values() for env in spec.visible_envs))


@dataclass
class Backend:
    """One detected (or explicitly chosen) vendor and its torch device API."""

    vendor: str
    device_type: str
    visible_envs: Tuple[str, ...] = ()
    query_cmd: str = ""
    triton_targets: Tuple[str, ...] = ()
    platform: str = ""  # canonical platform/model label (e.g. "MetaX C550")
    source: str = ""
    api: Any = field(default=None, repr=False)
    _api_loaded: bool = field(default=False, repr=False)

    def __str__(self) -> str:
        return f"{self.vendor}/{self.device_type}"

    def device_module(self) -> Any:
        """The torch device module (`torch.cuda`, `torch.musa`), or None."""
        if not self._api_loaded:
            self._api_loaded = True
            if self.api is None and self.device_type and self.device_type != "cpu":
                try:
                    import torch
                    self.api = getattr(torch, self.device_type, None)
                except Exception:
                    self.api = None
        return self.api

    def available(self) -> bool:
        if self.device_type == "cpu":
            return True
        api = self.device_module()
        if api is None:
            return False
        check = getattr(api, "is_available", None)
        try:
            return bool(check()) if check is not None else True
        except Exception:
            return False

    def device_count(self) -> int:
        if self.device_type == "cpu":
            return 0
        api = self.device_module()
        count = getattr(api, "device_count", None)
        if count is None:
            return 0
        try:
            return int(count())
        except Exception:
            return 0

    def synchronize(self) -> None:
        api = self.device_module()
        sync = getattr(api, "synchronize", None)
        if sync is not None:
            sync()

    def empty_cache(self) -> None:
        api = self.device_module()
        fn = getattr(api, "empty_cache", None)
        if fn is not None:
            fn()

    def graph_class(self) -> Any:
        """The device API's graph class (`CUDAGraph`, `MUSAGraph`), or None."""
        api = self.device_module()
        if api is None or not hasattr(api, "graph"):
            return None
        for name in ("CUDAGraph", "MUSAGraph"):
            cls = getattr(api, name, None)
            if cls is not None:
                return cls
        return None

    def graphs_supported(self) -> bool:
        return self.graph_class() is not None

    def visible_tokens(self, environ: Optional[Mapping[str, str]] = None) -> List[str]:
        """Device tokens from the first visibility variable that is set."""
        env = os.environ if environ is None else environ
        for key in self.visible_envs:
            raw = (env.get(key) or "").strip()
            if raw:
                return [token.strip() for token in raw.split(",") if token.strip()]
        return []

    def visible_devices(self, environ: Optional[Mapping[str, str]] = None) -> List[str]:
        """Visible tokens, or 0..device_count-1 when no variable is set."""
        tokens = self.visible_tokens(environ)
        if tokens:
            return tokens
        return [str(i) for i in range(self.device_count())]

    def pin_env(self, device: str) -> Dict[str, str]:
        """Environment that pins the process to one device token.

        Every visibility variable of the vendor gets the same token: MetaX and
        Hygon launchers read both their own variable and CUDA_VISIBLE_DEVICES,
        and FlagGems keeps them consistent for the same reason.
        """
        return dict.fromkeys(self.visible_envs, device)


def _normalize(vendor: str) -> str:
    key = vendor.strip().lower()
    return _ALIASES.get(key, key)


def _spec(vendor: str) -> VendorSpec:
    if vendor == "cpu":
        return CPU_SPEC
    spec = SPECS.get(vendor)
    if spec is None:
        raise ValueError(f"{vendor!r} is not a supported vendor "
                         f"({', '.join(sorted(SPECS))})")
    return spec


def _vendor_from_env(environ: Mapping[str, str]) -> Tuple[Optional[str], str]:
    if "PPU_SDK" in environ:
        return "thead", "env:PPU_SDK"
    for key in VENDOR_ENV_KEYS:
        raw = (environ.get(key) or "").strip()
        if raw:
            vendor = _normalize(raw)
            if vendor not in SPECS:
                raise ValueError(f"{key}={raw!r} is not a known vendor "
                                 f"({', '.join(sorted(SPECS))})")
            return vendor, f"env:{key}"
    # FlagTree's backend selector (e.g. FLAGTREE_BACKEND=metax) names the compiler
    # backend; the same vendor name, or its alias (maca -> metax).  Unlike the
    # FlagGems overrides above, an unknown value is ignored: it is not a vendor
    # override, and FlagGems may set it to a backend name this table lacks.
    raw = (environ.get("FLAGTREE_BACKEND") or "").strip()
    if raw:
        vendor = _normalize(raw)
        if vendor in SPECS:
            return vendor, "env:FLAGTREE_BACKEND"
    return None, ""


def _vendor_from_torch() -> Tuple[Optional[str], str]:
    try:
        import torch
    except Exception:
        return None, ""
    # Attributes checked by FlagGems' quick detection first.
    for name, spec in SPECS.items():
        if spec.torch_attr and hasattr(torch, spec.torch_attr):
            return name, f"torch.{spec.torch_attr}"
    version = getattr(torch, "version", None)
    if getattr(version, "maca", None) is not None:
        return "metax", "torch.version.maca"
    if getattr(version, "hip", None) is not None:
        return "hygon", "torch.version.hip"
    cuda = getattr(torch, "cuda", None)
    if cuda is not None:
        try:
            if cuda.is_available():
                prop = cuda.get_device_properties(0)
                name = str(getattr(prop, "name", "")).upper()
                if "NVIDIA" in name:
                    return "nvidia", "torch.cuda"
                if "METAX" in name or "MXC" in name:
                    return "metax", "torch.cuda"
                if "HYGON" in name:
                    return "hygon", "torch.cuda"
                if "PPU" in name:
                    return "thead", "torch.cuda"
        except Exception:
            pass
    return None, ""


def _query_ok(cmd: str) -> bool:
    args = shlex.split(cmd)
    if not args or shutil.which(args[0]) is None:
        return False
    try:
        done = subprocess.run(args, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                              timeout=10, check=False)
        return done.returncode == 0
    except Exception:
        return False


def detect(vendor: Optional[str] = None,
           environ: Optional[Mapping[str, str]] = None) -> Backend:
    """Detect the active backend (or build one for an explicit vendor name)."""
    source = "argument" if vendor else ""
    if vendor:
        claimed = vendor
        vendor = _normalize(vendor)
        if vendor not in SPECS and vendor != "cpu":
            raise ValueError(f"{claimed!r} is not a supported vendor "
                             f"({', '.join(sorted(SPECS))})")
    else:
        vendor, source = _vendor_from_env(os.environ if environ is None else environ)
    if not vendor:
        vendor, source = _vendor_from_torch()
    if not vendor:
        for name, spec in SPECS.items():
            if spec.query_cmd and _query_ok(spec.query_cmd):
                vendor, source = name, f"query:{spec.query_cmd}"
                break
    if not vendor:
        vendor, source = "cpu", "default"
    spec = _spec(vendor)
    return Backend(vendor=spec.vendor, device_type=spec.device_type,
                   visible_envs=spec.visible_envs, query_cmd=spec.query_cmd,
                   triton_targets=spec.triton_targets, platform=spec.platform,
                   source=source)


_CURRENT: Optional[Backend] = None


def current() -> Backend:
    """The process's backend, detected once per process."""
    global _CURRENT
    if _CURRENT is None:
        _CURRENT = detect()
    return _CURRENT


def set_current(backend: Optional[Backend]) -> None:
    """Replace the cached backend (tests); None resets to detect-on-next-use."""
    global _CURRENT
    _CURRENT = backend


def hide_devices(environ: Optional[Dict[str, str]] = None) -> None:
    """Hide every accelerator from this process (offline compile workers)."""
    env = os.environ if environ is None else environ
    for key in ALL_VISIBLE_ENVS:
        env[key] = ""


def describe(backend: Optional[Backend] = None) -> str:
    b = backend or current()
    envs = ",".join(b.visible_envs) or "-"
    graphs = "yes" if b.graphs_supported() else "no"
    name = f"{b.vendor}/{b.device_type}" + (f" ({b.platform})" if b.platform else "")
    return (f"{name} via {b.source or 'detect'}; "
            f"visible={envs}; graphs={graphs}")


if __name__ == "__main__":
    print(describe())
