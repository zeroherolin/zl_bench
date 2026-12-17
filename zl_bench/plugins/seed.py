"""pytest plugin: seed random/numpy/torch RNG for reproducible benchmark inputs.

Data-dependent kernels (sort, topk, nonzero, ...) have value-dependent latency;
a fixed seed makes every run generate byte-identical inputs, so the latency
delta between two runs reflects the change under test, not the input data.
"""

from __future__ import annotations

import sys

_SEED = 0


def pytest_configure(config):
    seed = _SEED
    # random.seed too: some kits (cutlass_scaled_mm) pick cases via random.shuffle.
    import random
    random.seed(seed)
    seeded = ["random"]
    try:
        import numpy as _np
        _np.random.seed(seed)
        seeded.append("numpy")
    except Exception:
        pass
    try:
        import torch
    except Exception as exc:  # torch missing should never happen here, stay safe
        from ..term_style import tag
        print(f"{tag('[seed-plugin]')} torch unavailable, "
              f"seeded {'+'.join(seeded)} only: {exc}",
              file=sys.stderr)
        return
    torch.manual_seed(seed)
    from .. import backends
    backend = backends.current()
    api = backend.device_module()
    seed_all = getattr(api, "manual_seed_all", None) if api is not None else None
    if seed_all is not None:
        try:
            available = bool(api.is_available()) if hasattr(api, "is_available") else True
        except Exception:
            available = False
        if available:
            seed_all(seed)
    seeded.append("torch")
    from ..term_style import tag
    print(f"{tag('[seed-plugin]')} manual_seed({seed}) for {'+'.join(seeded)} on {backend} "
          "— reproducible benchmark inputs/cases",
          file=sys.stderr, flush=True)
