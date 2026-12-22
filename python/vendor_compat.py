"""pytest plugin: runtime and operator compatibility fixes for target platforms.

PPU (thead) stack gaps that zl_bench bridges instead of dropping benchmarks:

- torch's ``nn.RNN``/``LSTM``/``GRU`` flatten parameters through
  ``torch._cudnn_rnn_flatten_weight``, which PPU's ACDNN rejects
  (``ACDNN_STATUS_NOT_SUPPORTED`` / "unsupported rnn mode").  Disable
  ``torch._use_cudnn_rnn_flatten_weight`` so modules keep their ordinary
  parameter list, and let FlagGems' out-variant benchmark retry its layout
  probe under ``flag_gems.use_gems()`` like its existing enflame fallback.
- Several PPU vendor overrides (``mv``, ``renorm``, ``bmm``, ``repeat``,
  ``index_copy``, ``nanmedian``, ``nanmedian_dim`` and
  ``_unsafe_masked_index_put_accumulate``) call Triton kernels directly and
  return tensors without an autograd node, while the generic FlagGems
  implementation keeps a ``torch.autograd.Function``.  Route grad-enabled
  calls to the generic op and keep the PPU specialization for forward-only
  calls.
- PPU's ``linalg_cholesky`` specialization delegates large N to
  ``torch.linalg.cholesky_ex``, which inside ``flag_gems.use_gems()`` would
  re-enter the generic ``linalg_cholesky_ex`` kernel (N > 64 unsupported).
  Exclude ``linalg_cholesky_ex`` from the candidate's ``use_gems()`` scope so
  the native cuSOLVER path is used as intended.

MTT (mthreads) stack gaps bridged the same way:

- torch_musa keeps ``torch.cuda`` as a stub (``is_cuda`` false, device calls
  raise) unless the installed ``torchada`` adapter is imported.  Upstream only
  imports it for cudagraph-mode collection, so import it for every MTT run;
  FlagGems ops that query ``torch.cuda`` or ``Tensor.is_cuda`` then work as on
  the other accelerator vendors.
- Several FlagGems modules import the generic radix ``sort``/``sort_stable``
  directly from ``flag_gems.ops.sort`` instead of going through the vendor
  override.  The generic radix sort allocates ``torch.uint32`` tensors, which
  torch_musa rejects (``SetMUTensorDType Unsupported tensor dtype: UInt32``),
  while FlagGems' MTT sort override implements the same interface without
  uint32.  Rebind those module-level imports to the vendor override.
- FlagGems' SVD kernels gate on ``Tensor.is_cuda``, which is false for MUSA
  tensors (``torch.musa`` is a separate device API rather than a patched
  ``torch.cuda``).  Accept MUSA float32/low-precision matrices alongside CUDA
  ones so the same Triton kernels run on MTT.
- Several MTT vendor overrides call Triton kernels directly and return tensors
  without an autograd node while the generic FlagGems op keeps a
  ``torch.autograd.Function`` (same class of gap as the PPU overrides above).
  Route grad-enabled calls of those ops to the generic implementation; the
  generic sort's radix helper is pointed at the MTT vendor radix sort so the
  fallback does not allocate MUSA-unsupported uint32 tensors.
- FlagTree's MUSA libdevice is missing several fp32 entries FlagGems kernels
  use: ``add_rn`` only maps fp64 (unary derivative kernels hit ``KeyError:
  (float32, float32)``), and ``rcp_rn``/``nearbyint`` raise
  ``NotImplementedError`` (fake-quantize).  Supply fp32 ``add_rn`` as a plain
  Triton add (same round-to-nearest semantics), ``rcp_rn`` through the
  existing ``__mt_div_rte`` division symbol, and ``nearbyint`` through
  ``__mt_rint`` (both round-to-nearest-even).
- PyTorch 2.7 (the MTT stack) lacks ``torch.library.get_kernel``, so FlagGems'
  ``cholesky`` cannot capture the native kernel for N > 64.  Delegate those
  orders to FlagGems' ``linalg_cholesky`` (also registered for the device),
  which covers arbitrary N.  FlagGems' ``linalg_eigvals`` entries are pure
  native-kernel delegates and have no non-recursive fallback without
  ``get_kernel``; exclude them from the benchmark's ``use_gems()`` scope so the
  native MUSA kernel runs directly, as FlagGems intends.
- torch_musa's sparse support omits several metadata primitives that FlagGems
  sparse ops call outside ``use_gems()`` (the benchmarks pass the sparse entry
  directly): ``aten::dense_dim`` and ``aten::sparse_resize_`` have no
  ``SparsePrivateUse1``/``SparseCsrPrivateUse1`` kernel, the size-only
  ``torch.sparse_coo_tensor(size=...)`` constructor dispatches to the missing
  ``aten::_sparse_coo_tensor_with_dims``, dense-to-CSR/CSC conversion is not
  registered, and CSC ``ccol_indices``/``row_indices`` readers reject MUSA CSC
  tensors.  Register the FlagGems ``dense_dim`` helper and a metadata-swap
  ``sparse_resize_`` for both sparse keys, build the empty COO template from
  empty indices/values, convert dense CSR/CSC through CPU, and keep the CSC
  component buffers attached to the tensor across ``to(device)`` so the
  metadata readers can return them.
- FlagGems' ``histogram_bin_ct``/``histogram_bins_tensor`` call
  ``torch.bucketize`` directly while the benchmark runs them through
  ``set_gems`` (no ``use_gems`` scope); torch_musa's native bucketize rejects
  float64 (the test's second dtype) while FlagGems' generic bucketize handles
  it.  Route the module's ``bucketize`` call through FlagGems.
- torch_musa's ``quantize_per_tensor`` only implements qint8/quint8, but
  ``int_repr`` benchmarks qint32 as well.  Build qint32 affine tensors from a
  rounded/clamped int32 representation with ``_make_per_tensor_quantized_tensor``
  (which torch_musa supports).
- ``_coalesce``'s ``out=`` path uses ``out.copy_(res)``, which has no
  ``Sparsemusa`` ``_copy_from`` kernel; replace ``out``'s storage with the
  coalesced result via the ``data`` setter instead.
- FlagGems' flash-attention forward filters its tuned configs through ``keep``,
  whose CUDA block sizes drop every MTT config (32x32) and leave an empty
  autotune list; install the MTT attention configs on the autotuner.
- The ``linalg_lu_out`` and ``linalg_lu_factor_ex_out`` benchmarks skip their
  pivot=True out case off CUDA and only sweep pivot=False, which musolver does
  not implement on MTT.  Emit the pivot=True out case on MTT instead.
- torch_musa's ``aten::_embedding_bag`` only accepts float32 output; the
  embedding-bag backward benchmarks build their inputs with it for float16/
  bfloat16 too.  Route non-float32 calls to FlagGems' implementation.
- FlagGems-vllm's MTT ``scaled_int8_quant`` override lacks the generic
  ``scale=None, azp=None`` defaults, and its fp32-router and ViT-attention
  adapters reject ``musa`` devices in ``device.type`` checks; wrap the entry
  point with defaults and accept MUSA in those checks.
- torch_musa's weighted ``torch.bincount`` only accepts float32 weights;
  compute half/bfloat16 weights through float32 and cast the result back.
- FlagGems' ``put``/``put_`` kernels emit a PTX trap via inline asm whose
  ``=r`` output constraint FlagTree's MUSA llc rejects, and ``frexp``'s NaN
  test lowers to an ``llvm.is.fpclass`` symbol that MUSA lld cannot relocate.
  Replace the trap with ``tl.device_assert`` and compute frexp from IEEE-754
  bit patterns instead (exact match to native on all dtypes).
- FlagGems' MTT ``lcm`` override assumes a small lookup table and miscompiles
  with an unrolled binary GCD on large int32 tensors; point ``lcm`` at the
  generic implementation with a non-unrolled Stein loop
  (``mthreads_compat_kernels.binary_gcd``).  MUSA llc also rejects ``bf16
  select`` in the ``ge``/``ge_`` comparison kernels and fp64 casts/division in
  ``hypot_backward``/``foreach_maximum_backward``; rewrite those kernel sources
  with ``tl.where``/float32 intermediates.  The unrolled ``static_range`` loop
  in ``_bn_bwd_tile_kernel`` hangs on MUSA, so run it as a runtime ``tl.range``.
- torch_musa lacks several tensor/operator paths the benchmarks exercise:
  nested-tensor ``size``/``strides``/``storage_offsets``/``view_from_buffer``
  and ``jagged_to_padded_dense`` (register MUSA implementations and a view
  shim), sparse compressed/COO constructors and sparse ``out=`` updates
  (provide constructor shims and update ``out``'s values/data instead of a
  missing sparse copy), fp64 ``clamp``/``norm`` (compute on CPU) and fp64
  ``ctc_loss`` (route to FlagGems), and missing native ``aten`` ops
  (``hash_tensor``, ``_fused_rms_norm_backward``, ``_cudnn_rnn*``,
  ``cudnn_convolution``) routed to FlagGems.
- FlagGems-vllm's remaining CUDA-only device checks accept MUSA, including the
  custom-op closure behind ``fused_minimax_m3_qknorm_rope_kv_insert``.  The
  installed ``deep_gemm``/``mate`` 0.2.0 lacks the newer scale-layout transform
  and paged MQA logits entry points: supply an identity layout transform, adapt
  ``fp8_fp4_paged_mqa_logits`` to ``fp8_paged_mqa_logits`` for FP8 queries, and
  compute the paged-MQA metadata schedule in Python for batches above mate's
  128-batch limit.  Drop the ``launch_pdl`` launch option that FlagTree's MUSA
  launcher rejects.
- Some vendor-native vLLM baselines cannot run on MUSA (missing int4pack and
  flash-attn extensions, cuDNN convolution/RNN entries, and the bfloat16
  ``indexer_k_quant_and_cache`` kernel that hits a MUSA launch timeout).  Mark
  the corresponding benchmarks ``skip_native`` for MTT, and degrade the
  indexer bfloat16 baseline to gems-only through the framework's
  ``NotImplementedError`` path.  The MTT ``mhc`` kernels accept MUSA devices.
"""

from __future__ import annotations

import importlib
import sys
import types

# PPU vendor overrides whose generic FlagGems module keeps the autograd wrapper.
_PPU_AUTOGRAD_FALLBACKS = (
    ("mv", "flag_gems.ops.mv", "mv"),
    ("renorm", "flag_gems.ops.renorm", "renorm"),
    ("bmm", "flag_gems.ops.bmm", "bmm"),
    ("repeat", "flag_gems.ops.repeat", "repeat"),
    ("index_copy", "flag_gems.ops.index_copy_", "index_copy"),
    ("nanmedian", "flag_gems.ops.nanmedian", "nanmedian"),
    ("nanmedian_dim", "flag_gems.ops.nanmedian", "nanmedian_dim"),
    (
        "_unsafe_masked_index_put_accumulate",
        "flag_gems.ops._unsafe_masked_index_put_accumulate",
        "_unsafe_masked_index_put_accumulate",
    ),
)

# Modules that import the generic sort helpers directly, bypassing FlagGems'
# vendor override (module path, imported name, flag_gems attribute name).
_MTHREADS_SORT_BINDINGS = (
    ("flag_gems.ops._sparse_log_softmax", "sort", "sort"),
    ("flag_gems.ops._sparse_sum_backward", "sort", "sort"),
    ("flag_gems.ops._sparse_softmax_backward_data", "sort", "sort"),
    ("flag_gems.ops.sparse_csr_prod", "sort", "sort"),
    ("flag_gems.ops.nanquantile", "sort_stable", "sort_stable"),
    ("flag_gems.ops.msort", "sort_stable", "sort_stable"),
)

# MTT vendor overrides whose generic FlagGems module keeps the autograd wrapper.
_MTHREADS_AUTOGRAD_FALLBACKS = (
    ("amax", "flag_gems.ops.amax", "amax"),
    ("atan2", "flag_gems.ops.atan2", "atan2"),
    ("celu", "flag_gems.ops.celu", "celu"),
    ("channel_shuffle", "flag_gems.ops.channel_shuffle", "channel_shuffle"),
    ("geometric", "flag_gems.ops.geometric", "geometric"),
    ("geometric_", "flag_gems.ops.geometric", "geometric_"),
    ("igamma", "flag_gems.ops.igamma", "igamma"),
    ("im2col", "flag_gems.ops.im2col", "im2col"),
    ("index_add", "flag_gems.ops.index_add", "index_add"),
    ("index_add_", "flag_gems.ops.index_add", "index_add_"),
    ("index_copy", "flag_gems.ops.index_copy_", "index_copy"),
    ("index_copy_", "flag_gems.ops.index_copy_", "index_copy_"),
    ("kthvalue", "flag_gems.ops.kthvalue", "kthvalue"),
    ("linalg_householder_product", "flag_gems.ops.linalg_householder_product",
     "linalg_householder_product"),
    ("linalg_inv_ex", "flag_gems.ops.linalg_inv_ex", "linalg_inv_ex"),
    ("log", "flag_gems.ops.log", "log"),
    ("log10", "flag_gems.ops.log10", "log10"),
    ("log10_", "flag_gems.ops.log10", "log10_"),
    ("log10_out", "flag_gems.ops.log10", "log10_out"),
    ("max", "flag_gems.ops.max", "max"),
    ("max_dim", "flag_gems.ops.max", "max_dim"),
    ("median", "flag_gems.ops.median", "median"),
    ("median_dim", "flag_gems.ops.median", "median_dim"),
    ("median_dim_values", "flag_gems.ops.median", "median_dim_values"),
    ("median_out", "flag_gems.ops.median", "median_out"),
    ("min", "flag_gems.ops.min", "min"),
    ("min_dim", "flag_gems.ops.min", "min_dim"),
    ("mul", "flag_gems.ops.mul", "mul"),
    ("mul_", "flag_gems.ops.mul", "mul_"),
    ("mv", "flag_gems.ops.mv", "mv"),
    ("nanmedian", "flag_gems.ops.nanmedian", "nanmedian"),
    ("nanmedian_dim", "flag_gems.ops.nanmedian", "nanmedian_dim"),
    ("norm", "flag_gems.ops.norm", "norm"),
    ("constant_pad_nd", "flag_gems.ops.pad", "constant_pad_nd"),
    ("pad", "flag_gems.ops.pad", "pad"),
    ("repeat", "flag_gems.ops.repeat", "repeat"),
    ("sort", "flag_gems.ops.sort", "sort"),
    ("sort_stable", "flag_gems.ops.sort", "sort_stable"),
    ("triangular_solve", "flag_gems.ops.triangular_solve", "triangular_solve"),
    ("triangular_solve_out", "flag_gems.ops.triangular_solve",
     "triangular_solve_out"),
)

_patched_ops = set()
_patched_mthreads_ops = set()
_patched_base = False
_patched_mthreads_sort = False
_reported = set()


def _log(message: str) -> None:
    from term_style import tag

    print(f"{tag('[vendor-compat-plugin]')} {message}", file=sys.stderr, flush=True)


def _is_acdnn_rnn_error(exc: BaseException) -> bool:
    text = str(exc)
    return "ACDNN_STATUS_NOT_SUPPORTED" in text or "unsupported rnn mode" in text


def apply_torch_compat(torch, vendor: str) -> bool:
    """Apply PPU torch runtime workarounds; True when something changed."""
    if vendor != "thead":
        return False
    fn = getattr(torch, "_use_cudnn_rnn_flatten_weight", None)
    if fn is None or getattr(fn, "_zl_disabled", False):
        return False
    def disabled():
        return False
    disabled._zl_disabled = True
    torch._use_cudnn_rnn_flatten_weight = disabled
    return True


def _has_requires_grad(args, kwargs, torch) -> bool:
    def check(value):
        if isinstance(value, torch.Tensor):
            return bool(value.requires_grad)
        if isinstance(value, (list, tuple)):
            return any(check(item) for item in value)
        return False

    return any(check(value) for value in (*args, *kwargs.values()))


def _replace_config_entry(flag_gems, name: str, func) -> None:
    config = getattr(flag_gems, "_FULL_CONFIG", None)
    if not isinstance(config, (list, tuple)):
        return
    changed = False
    updated = []
    for entry in config:
        if isinstance(entry, (list, tuple)) and entry and (
            entry[0] == name
            or (isinstance(entry[0], str) and entry[0].replace(".", "_") == name)
        ):
            entry = (entry[0], func, *entry[2:])
            changed = True
        updated.append(entry)
    if changed:
        flag_gems._FULL_CONFIG = tuple(updated)


def _wrap_with_generic(flag_gems, name: str, generic_fn) -> bool:
    vendor_fn = getattr(flag_gems, name, None)
    if vendor_fn is None or vendor_fn is generic_fn:
        return False
    def wrapper(*args, **kwargs):
        import torch

        if torch.is_grad_enabled() and _has_requires_grad(args, kwargs, torch):
            return generic_fn(*args, **kwargs)
        return vendor_fn(*args, **kwargs)

    wrapper.__name__ = name
    wrapper.__doc__ = getattr(vendor_fn, "__doc__", None)
    wrapper._zl_vendor_fn = vendor_fn
    setattr(flag_gems, name, wrapper)
    _replace_config_entry(flag_gems, name, wrapper)
    return True


def apply_autograd_compat(flag_gems) -> list:
    """Wrap PPU vendor ops that lose autograd with the generic FlagGems entry."""
    applied = []
    for name, module_name, attr in _PPU_AUTOGRAD_FALLBACKS:
        if name in _patched_ops:
            continue
        module = importlib.import_module(module_name)
        generic_fn = getattr(module, attr)
        if _wrap_with_generic(flag_gems, name, generic_fn):
            applied.append(name)
        _patched_ops.add(name)
    return applied


def _patch_mthreads_svd() -> list:
    """Let FlagGems' SVD device checks accept MUSA matrices."""
    try:
        import torch
        module = importlib.import_module("flag_gems.ops.svd")
    except Exception:
        return []
    if getattr(module, "_zl_mthreads_svd", False):
        return []
    applied = []
    for name, dtypes in (
        ("_is_float32_cuda_matrix", (torch.float32,)),
        ("_is_low_precision_cuda_matrix", (torch.float16, torch.bfloat16)),
    ):
        original = getattr(module, name, None)
        if original is None:
            continue

        def patched(tensor, __orig=original, __dtypes=dtypes):
            if __orig(tensor):
                return True
            device = getattr(tensor, "device", None)
            return (
                device is not None
                and getattr(device, "type", None) == "musa"
                and tensor.dtype in __dtypes
                and tensor.dim() >= 2
            )

        patched.__name__ = name
        setattr(module, name, patched)
        applied.append(f"flag_gems.ops.svd.{name}")
    module._zl_mthreads_svd = True
    return applied


def apply_mthreads_autograd_compat(flag_gems) -> list:
    """Wrap MTT vendor ops that lose autograd with the generic FlagGems entry."""
    applied = []
    for name, module_name, attr in _MTHREADS_AUTOGRAD_FALLBACKS:
        if name in _patched_mthreads_ops:
            continue
        try:
            module = importlib.import_module(module_name)
        except Exception:
            continue
        generic_fn = getattr(module, attr, None)
        if generic_fn is None:
            continue
        if _wrap_with_generic(flag_gems, name, generic_fn):
            applied.append(name)
        _patched_mthreads_ops.add(name)
    return applied


def _patch_mthreads_generic_sort() -> list:
    """Point the generic sort fallback's radix helper at the MTT vendor sort."""
    try:
        generic = importlib.import_module("flag_gems.ops.sort")
        vendor = importlib.import_module(
            "flag_gems.runtime.backend._mthreads.ops.sort")
    except Exception:
        return []
    vendor_radix = getattr(vendor, "radix_sort", None)
    if vendor_radix is None or getattr(generic, "radix_sort", None) is vendor_radix:
        return []
    generic.radix_sort = vendor_radix
    return ["flag_gems.ops.sort.radix_sort"]


def _patch_mthreads_libdevice() -> list:
    """Fill the MUSA libdevice gaps FlagGems kernels rely on."""
    try:
        from triton.language import core
        from triton.language.extra.musa import libdevice
    except Exception:
        return []
    applied = []
    original_add_rn = getattr(libdevice, "add_rn", None)
    if original_add_rn is not None and not getattr(
        original_add_rn, "_zl_mthreads_add_rn", False
    ):
        @core.extern
        def add_rn(arg0, arg1, _semantic=None):
            value = _semantic.to_tensor(arg0)
            if value.dtype == core.dtype("fp32"):
                return core.add(arg0, arg1, _semantic=_semantic)
            return original_add_rn(arg0, arg1, _semantic=_semantic)

        add_rn._zl_mthreads_add_rn = True
        libdevice.add_rn = add_rn
        applied.append("triton.language.extra.musa.libdevice.add_rn")

    if not getattr(getattr(libdevice, "rcp_rn", None), "_zl_mthreads_rcp_rn", False):
        @core.extern
        def rcp_rn(arg0, _semantic=None):
            return core.extern_elementwise("", "", [1.0, arg0], {
                (core.dtype("fp32"), core.dtype("fp32")):
                    ("__mt_div_rte_f32", core.dtype("fp32")),
                (core.dtype("fp64"), core.dtype("fp64")):
                    ("__mt_div_rte_f64", core.dtype("fp64")),
            }, is_pure=True, _semantic=_semantic)

        rcp_rn._zl_mthreads_rcp_rn = True
        libdevice.rcp_rn = rcp_rn
        applied.append("triton.language.extra.musa.libdevice.rcp_rn")

    if not getattr(getattr(libdevice, "nearbyint", None),
                   "_zl_mthreads_nearbyint", False):
        @core.extern
        def nearbyint(arg0, _semantic=None):
            return core.extern_elementwise("", "", [arg0], {
                (core.dtype("fp32"), ):
                    ("__mt_rint_f32", core.dtype("fp32")),
                (core.dtype("fp64"), ):
                    ("__mt_rint_f64", core.dtype("fp64")),
            }, is_pure=True, _semantic=_semantic)

        nearbyint._zl_mthreads_nearbyint = True
        libdevice.nearbyint = nearbyint
        applied.append("triton.language.extra.musa.libdevice.nearbyint")
    return applied


def _patch_mthreads_cholesky(flag_gems) -> list:
    """Route FlagGems cholesky's N > 64 fallback to linalg_cholesky on MTT."""
    try:
        module = importlib.import_module("flag_gems.ops.cholesky")
    except Exception:
        return []
    original = getattr(module, "cholesky", None)
    if original is None or getattr(original, "_zl_mthreads_cholesky", False):
        return []

    def cholesky(A, upper=False):
        import torch
        if (
            A.dim() >= 2
            and A.shape[-2] == A.shape[-1]
            and A.shape[-1] > 64
        ):
            return torch.linalg.cholesky(A, upper=upper)
        return original(A, upper=upper)

    cholesky.__name__ = "cholesky"
    cholesky.__doc__ = getattr(original, "__doc__", None)
    cholesky._zl_vendor_fn = original
    cholesky._zl_mthreads_cholesky = True
    flag_gems.cholesky = cholesky
    _replace_config_entry(flag_gems, "cholesky", cholesky)
    return ["flag_gems.cholesky"]


_mthreads_libraries = []
_mthreads_patched_modules = set()
_mthreads_rebound_functions = []
_mthreads_patched_kernels = set()

_MTT_SKIP_NATIVE_TESTS = {
    "test_convert_weight_to_int4pack": (
        "torch_musa has no PrivateUse1 kernel for aten::_convert_weight_to_int4pack; "
        "only the FlagGems candidate is measured"
    ),
    "test_weight_int4pack_mm": (
        "torch_musa has no PrivateUse1 kernel for aten::_convert_weight_to_int4pack "
        "and aten::_weight_int4pack_mm; only the FlagGems candidate is measured"
    ),
    "test_flash_attn_varlen_func": (
        "vllm.vllm_flash_attn requires CUDA flash attention extensions that the "
        "MUSA vLLM build does not provide"
    ),
    "test_cudnn_rnn_backward": (
        "torch_musa has no PrivateUse1 kernel for aten::_cudnn_rnn/_cudnn_rnn_backward"
    ),
    "test_cudnn_convolution_backward": (
        "torch_musa has no PrivateUse1 kernel for torch.cudnn_convolution"
    ),
    "test_cudnn_rnn_flatten_weight": (
        "torch_musa has no PrivateUse1 kernel for aten::_cudnn_rnn_flatten_weight"
    ),
}


def _patch_mthreads_sparse() -> list:
    """Bridge torch_musa's missing sparse metadata primitives."""
    import torch

    if getattr(torch, "_zl_mthreads_sparse", False):
        return []
    applied = []
    try:
        from flag_gems.ops.dense_dim import dense_dim
        lib = torch.library.Library("aten", "IMPL")
        for key in ("SparsePrivateUse1", "SparseCsrPrivateUse1"):
            lib.impl("dense_dim", dense_dim, key)
        _mthreads_libraries.append(lib)
        applied.append("aten::dense_dim[Sparse*PrivateUse1]")
    except Exception:
        pass

    def sparse_resize(self, size, sparse_dim, dense_dim):
        values = self._values()
        indices = self._indices()
        new = torch.sparse_coo_tensor(
            indices,
            values,
            tuple(size),
            is_coalesced=self.is_coalesced(),
        )
        self.data = new
        return self

    try:
        lib = torch.library.Library("aten", "IMPL")
        lib.impl("sparse_resize_", sparse_resize, "SparsePrivateUse1")
        _mthreads_libraries.append(lib)
        applied.append("aten::sparse_resize_[SparsePrivateUse1]")
    except Exception:
        pass

    original = getattr(torch, "sparse_coo_tensor", None)
    if original is not None and not getattr(original, "_zl_mthreads_size", False):
        def sparse_coo_tensor(indices=None, values=None, size=None, **kwargs):
            if indices is None and values is None and size is not None:
                device = kwargs.get("device", None)
                if device is not None and str(device).startswith("musa"):
                    dtype = kwargs.get("dtype", None) or torch.get_default_dtype()
                    size_tuple = tuple(int(d) for d in size)
                    idx = torch.empty(
                        (len(size_tuple), 0), dtype=torch.long, device=device
                    )
                    val = torch.empty((0,), dtype=dtype, device=device)
                    return original(idx, val, size, **kwargs)
            return original(indices, values, size, **kwargs)

        sparse_coo_tensor._zl_mthreads_size = True
        sparse_coo_tensor.__name__ = "sparse_coo_tensor"
        sparse_coo_tensor.__doc__ = getattr(original, "__doc__", None)
        torch.sparse_coo_tensor = sparse_coo_tensor
        applied.append("torch.sparse_coo_tensor(size=...)")

    # CSC component buffers are not readable through torch_musa's CSR-only
    # metadata kernels; keep the buffers attached to tensors built on/ moved to
    # MUSA and let Tensor.ccol_indices()/row_indices() return them.
    csc_ctor = getattr(torch, "sparse_csc_tensor", None)
    if csc_ctor is not None and not getattr(csc_ctor, "_zl_mthreads_csc", False):
        def sparse_csc_tensor(ccol_indices, row_indices, values, size=None, **kwargs):
            if size is None:
                tensor = csc_ctor(ccol_indices, row_indices, values, **kwargs)
            else:
                tensor = csc_ctor(
                    ccol_indices, row_indices, values, size, **kwargs
                )
            device = tensor.device
            tensor._zl_mthreads_ccol = (
                ccol_indices
                if ccol_indices.device == device
                else ccol_indices.to(device)
            )
            tensor._zl_mthreads_row = (
                row_indices
                if row_indices.device == device
                else row_indices.to(device)
            )
            return tensor

        sparse_csc_tensor._zl_mthreads_csc = True
        sparse_csc_tensor.__name__ = "sparse_csc_tensor"
        sparse_csc_tensor.__doc__ = getattr(csc_ctor, "__doc__", None)
        torch.sparse_csc_tensor = sparse_csc_tensor
        applied.append("torch.sparse_csc_tensor(buffers)")

    orig_ccol = getattr(torch.Tensor, "ccol_indices", None)
    if orig_ccol is not None and not getattr(orig_ccol, "_zl_mthreads", False):
        def ccol_indices(self):
            value = getattr(self, "_zl_mthreads_ccol", None)
            if value is not None:
                return value
            return orig_ccol(self)

        ccol_indices._zl_mthreads = True
        torch.Tensor.ccol_indices = ccol_indices
        applied.append("Tensor.ccol_indices")

    orig_row = getattr(torch.Tensor, "row_indices", None)
    if orig_row is not None and not getattr(orig_row, "_zl_mthreads", False):
        def row_indices(self):
            value = getattr(self, "_zl_mthreads_row", None)
            if value is not None:
                return value
            return orig_row(self)

        row_indices._zl_mthreads = True
        torch.Tensor.row_indices = row_indices
        applied.append("Tensor.row_indices")

    orig_to = getattr(torch.Tensor, "to", None)
    if orig_to is not None and not getattr(orig_to, "_zl_mthreads_csc", False):
        def to(self, *args, **kwargs):
            result = orig_to(self, *args, **kwargs)
            if self.layout in (torch.sparse_csc, torch.sparse_bsc):
                ccol = getattr(self, "_zl_mthreads_ccol", None)
                row = getattr(self, "_zl_mthreads_row", None)
                if ccol is not None and result is not self:
                    result._zl_mthreads_ccol = ccol.to(result.device)
                    if row is not None:
                        result._zl_mthreads_row = row.to(result.device)
            return result

        to._zl_mthreads_csc = True
        torch.Tensor.to = to
        applied.append("Tensor.to(sparse CSC buffers)")

    orig_to_sparse = getattr(torch.Tensor, "to_sparse", None)
    if orig_to_sparse is not None and not getattr(
        orig_to_sparse, "_zl_mthreads", False
    ):
        def to_sparse(self, *args, **kwargs):
            layout = kwargs.get("layout", None)
            if layout is None and args and isinstance(args[0], torch.layout):
                layout = args[0]
            if self.device.type == "musa" and layout in (
                torch.sparse_csr,
                torch.sparse_csc,
                torch.sparse_bsr,
                torch.sparse_bsc,
            ):
                cpu = self.cpu()
                sp_cpu = orig_to_sparse(cpu, *args, **kwargs)
                moved = sp_cpu.to(self.device)
                if layout in (torch.sparse_csc, torch.sparse_bsc):
                    moved._zl_mthreads_ccol = sp_cpu.ccol_indices().to(
                        self.device
                    )
                    moved._zl_mthreads_row = sp_cpu.row_indices().to(
                        self.device
                    )
                return moved
            return orig_to_sparse(self, *args, **kwargs)

        to_sparse._zl_mthreads = True
        torch.Tensor.to_sparse = to_sparse
        applied.append("Tensor.to_sparse(CSR/CSC via CPU)")

    for name, layout in (
        ("to_sparse_csr", torch.sparse_csr),
        ("to_sparse_csc", torch.sparse_csc),
        ("to_sparse_bsr", torch.sparse_bsr),
        ("to_sparse_bsc", torch.sparse_bsc),
    ):
        orig = getattr(torch.Tensor, name, None)
        if orig is None or getattr(orig, "_zl_mthreads", False):
            continue

        def convert(self, *args, __orig=orig, __layout=layout, **kwargs):
            if self.device.type == "musa":
                cpu = self.cpu()
                sp_cpu = __orig(cpu, *args, **kwargs)
                moved = sp_cpu.to(self.device)
                if __layout in (torch.sparse_csc, torch.sparse_bsc):
                    moved._zl_mthreads_ccol = sp_cpu.ccol_indices().to(
                        self.device
                    )
                    moved._zl_mthreads_row = sp_cpu.row_indices().to(
                        self.device
                    )
                return moved
            return __orig(self, *args, **kwargs)

        convert._zl_mthreads = True
        setattr(torch.Tensor, name, convert)
        applied.append(f"Tensor.{name}(via CPU)")

    torch._zl_mthreads_sparse = True
    return applied


def _patch_mthreads_triton_gaps() -> list:
    """Replace put's inline-asm trap and frexp's fpclass lowering on MUSA."""
    try:
        kernels = importlib.import_module("mthreads_compat_kernels")
    except Exception:
        return []
    applied = []
    for module_name in ("flag_gems.ops.put", "flag_gems.ops.put_"):
        try:
            module = importlib.import_module(module_name)
        except Exception:
            continue
        if getattr(module, "_zl_mthreads_trap", False):
            continue
        module._trap_if = kernels.trap_if
        module._zl_mthreads_trap = True
        applied.append(f"{module_name}._trap_if")
    try:
        module = importlib.import_module("flag_gems.ops.frexp")
    except Exception:
        module = None
    if module is not None and not getattr(module, "_zl_mthreads_frexp", False):
        module._frexp_func = kernels.frexp_func
        module._zl_mthreads_frexp = True
        applied.append("flag_gems.ops.frexp._frexp_func")
    return applied


def _patch_mthreads_bincount() -> list:
    """Support non-float32 weighted torch.bincount on MUSA."""
    import torch

    original = getattr(torch, "bincount", None)
    if original is None or getattr(original, "_zl_mthreads", False):
        return []

    def bincount(input, weights=None, minlength=0):
        if (
            isinstance(weights, torch.Tensor)
            and weights.device.type == "musa"
            and weights.dtype not in (torch.float32, torch.float64)
        ):
            result = original(
                input, weights=weights.float(), minlength=minlength
            )
            return result.to(weights.dtype)
        return original(input, weights=weights, minlength=minlength)

    bincount._zl_mthreads = True
    bincount.__name__ = "bincount"
    bincount.__doc__ = getattr(original, "__doc__", None)
    torch.bincount = bincount
    return ["torch.bincount(non-fp32 weights)"]


def _rewrite_function_source(module, func_name, replacements):
    """Recompile a module function with literal source substitutions."""
    import inspect
    import textwrap

    fn = getattr(module, func_name, None)
    if fn is None or getattr(fn, "_zl_mthreads_rewritten", False):
        return None
    try:
        src = textwrap.dedent(inspect.getsource(fn))
    except Exception:
        return None
    lines = src.splitlines()
    while lines and (
        not lines[0].strip() or lines[0].lstrip().startswith("@")
    ):
        lines.pop(0)
    src = "\n".join(lines)
    for old, new in replacements:
        if old not in src:
            return None
        src = src.replace(old, new)
    namespace = module.__dict__
    try:
        exec(compile(src, inspect.getsourcefile(fn), "exec"), namespace)
    except Exception:
        return None
    new_fn = namespace.get(func_name)
    if new_fn is None:
        return None
    new_fn._zl_mthreads_rewritten = True
    setattr(module, func_name, new_fn)
    return new_fn


def _rebind_flag_gems(flag_gems, module, name, fn) -> None:
    setattr(module, name, fn)
    ops_pkg = sys.modules.get("flag_gems.ops")
    if ops_pkg is not None:
        setattr(ops_pkg, name, fn)
    setattr(flag_gems, name, fn)
    _replace_config_entry(flag_gems, name, fn)


def _patch_mthreads_nested() -> list:
    """Bridge torch_musa's missing strided/jagged nested-tensor primitives."""
    import torch

    if getattr(torch, "_zl_mthreads_nested", False):
        return []
    torch._zl_mthreads_nested = True
    applied = []

    try:
        from torch._C import _dispatch_find_schema_or_throw

        nested_ctor = _dispatch_find_schema_or_throw(
            "aten::_nested_tensor_from_tensor_list", ""
        )
        composite_key = torch._C.DispatchKeySet(
            torch._C.DispatchKey.CompositeExplicitAutograd
        )
    except Exception:
        nested_ctor = None
        composite_key = None

    def _nested_size(self):
        parts = list(self.unbind())
        if not parts:
            return torch.tensor(1.0)
        return torch.stack(
            [torch.tensor(t.shape, dtype=torch.int64) for t in parts]
        )

    def _nested_strides(self):
        parts = list(self.unbind())
        if not parts:
            return torch.tensor(1.0)
        return torch.stack(
            [torch.tensor(t.stride(), dtype=torch.int64) for t in parts]
        )

    def _nested_offsets(self):
        parts = list(self.unbind())
        if not parts:
            return torch.tensor(1.0)
        return torch.tensor(
            [t.storage_offset() for t in parts], dtype=torch.int64
        )

    def _nested_view(buffer, nested_size, nested_strides, offsets):
        sizes = nested_size.cpu()
        strides = nested_strides.cpu()
        offs = offsets.cpu()
        views = []
        for i in range(sizes.shape[0]):
            shape = tuple(int(x) for x in sizes[i].tolist())
            stride = tuple(int(x) for x in strides[i].tolist())
            offset = int(offs[i].item())
            views.append(buffer.as_strided(shape, stride, offset))
        if not views:
            return torch._empty_affine_quantized(
                (0,), device=buffer.device
            )
        if nested_ctor is not None and composite_key is not None:
            return nested_ctor.redispatch_boxed(
                composite_key, views, None, None, None, None
            )
        return torch.nested.nested_tensor(views)

    def _jagged_to_padded(values, offsets, max_lengths, padding_value=0.0):
        if not isinstance(offsets, (list, tuple)):
            offsets = [offsets]
        if not isinstance(max_lengths, (list, tuple)):
            max_lengths = [max_lengths]
        offs = offsets[0].detach().cpu().tolist()
        batch = len(offs) - 1
        max_len = int(max_lengths[0])
        out = torch.full(
            (batch, max_len) + tuple(values.shape[1:]),
            padding_value,
            dtype=values.dtype,
            device=values.device,
        )
        for b in range(batch):
            start = int(offs[b])
            end = int(offs[b + 1])
            if end > start:
                out[b, : end - start].copy_(values[start:end])
        return out

    def _nested_is_same_size(self, other):
        if not isinstance(other, torch.Tensor) or not other.is_nested:
            return False
        return torch.equal(
            torch.ops.aten._nested_tensor_size.default(self),
            torch.ops.aten._nested_tensor_size.default(other),
        )

    def _nested_normal_(self, mean=0.0, std=1.0, *, generator=None):
        for part in self.unbind():
            part.normal_(mean, std, generator=generator)
        return self

    def _nested_empty_like(self, *args, **kwargs):
        comp_kwargs = {}
        if kwargs.get("dtype") is not None:
            comp_kwargs["dtype"] = kwargs["dtype"]
        if kwargs.get("device") is not None:
            comp_kwargs["device"] = kwargs["device"]
        comps = [torch.empty_like(t, **comp_kwargs) for t in self.unbind()]
        if not comps:
            return self
        if nested_ctor is not None and composite_key is not None:
            return nested_ctor.redispatch_boxed(
                composite_key,
                comps,
                kwargs.get("dtype"),
                None,
                kwargs.get("device"),
                None,
            )
        return torch.nested.nested_tensor(comps)

    try:
        lib = torch.library.Library("aten", "IMPL")
        lib.impl("_nested_tensor_size", _nested_size, "NestedTensorPrivateUse1")
        lib.impl(
            "_nested_tensor_strides", _nested_strides, "NestedTensorPrivateUse1"
        )
        lib.impl(
            "_nested_tensor_storage_offsets",
            _nested_offsets,
            "NestedTensorPrivateUse1",
        )
        lib.impl(
            "_nested_view_from_buffer", _nested_view, "NestedTensorPrivateUse1"
        )
        lib.impl("empty_like", _nested_empty_like, "NestedTensorPrivateUse1")
        lib.impl("normal_", _nested_normal_, "NestedTensorPrivateUse1")
        lib.impl("is_same_size", _nested_is_same_size, "NestedTensorPrivateUse1")
        lib.impl(
            "_jagged_to_padded_dense_forward",
            _jagged_to_padded,
            "PrivateUse1",
        )
        _mthreads_libraries.append(lib)
        applied.append(
            "nested size/strides/offsets/view/empty_like and "
            "jagged_to_padded_dense"
        )
    except Exception:
        pass

    try:
        module = importlib.import_module(
            "flag_gems.ops._nested_view_from_buffer"
        )
        if getattr(module, "_NATIVE_KERNEL", None) is None:
            class _ViewShim:
                def call_boxed(self, keyset, buffer, sizes, strides, offsets):
                    return _nested_view(buffer, sizes, strides, offsets)

            module._NATIVE_KERNEL = _ViewShim()
            module._NATIVE_KEYSET = None
            applied.append("flag_gems.ops._nested_view_from_buffer._NATIVE_KERNEL")
    except Exception:
        pass
    return applied


def _patch_mthreads_lcm(flag_gems) -> list:
    """Avoid the static-unrolled lcm GCD loop on MUSA and the unsafe LUT."""
    try:
        kernels = importlib.import_module("mthreads_compat_kernels")
        module = importlib.import_module("flag_gems.ops.lcm")
    except Exception:
        return []
    applied = []
    if getattr(module, "_binary_gcd", None) is not kernels.binary_gcd:
        module._binary_gcd = kernels.binary_gcd
        applied.append("flag_gems.ops.lcm._binary_gcd")
    try:
        vendor = importlib.import_module(
            "flag_gems.runtime.backend._mthreads.ops.lcm"
        )
    except Exception:
        vendor = None
    if vendor is not None and not getattr(
        vendor, "_zl_mthreads_lcm", False
    ):
        # The MTT vendor LUT assumes benchmark inputs in [0, 100); the shared
        # integer generator produces the full dtype range, which makes the
        # table index overflow and read out of bounds on large tensors.
        vendor.lcm = module.lcm
        vendor._zl_mthreads_lcm = True
        if getattr(flag_gems, "lcm", None) is not None:
            flag_gems.lcm = module.lcm
            _replace_config_entry(flag_gems, "lcm", module.lcm)
        applied.append("flag_gems.runtime.backend._mthreads.ops.lcm->generic")
    return applied


def _patch_mthreads_mhc(flag_gems) -> list:
    """Allow MUSA tensors through FlagGems' deprecated mHC device guards."""
    applied = []
    try:
        module = importlib.import_module(
            "flag_gems.deprecated.mhc.hc_head_fused_kernel"
        )
    except Exception:
        module = None
    if module is not None:
        old_fn = getattr(module, "hc_head_fused_kernel", None)
        fn = _rewrite_function_source(
            module,
            "hc_head_fused_kernel",
            [
                (
                    'if hs_flat.device.type != "cuda":',
                    'if hs_flat.device.type not in ("cuda", "musa"):',
                )
            ],
        )
        if fn is not None:
            _rebind_flag_gems(flag_gems, module, "hc_head_fused_kernel", fn)
            if old_fn is not None:
                _mthreads_rebound_functions.append((old_fn, fn))
            try:
                dep = importlib.import_module("flag_gems.deprecated.mhc")
                dep.hc_head_fused_kernel = fn
                importlib.import_module("flag_gems.deprecated").hc_head_fused_kernel = fn
            except Exception:
                pass
            applied.append("flag_gems.deprecated.mhc.hc_head_fused_kernel")
    try:
        module = importlib.import_module(
            "flag_gems.deprecated.mhc.hc_split_sinkhorn"
        )
    except Exception:
        module = None
    if module is not None:
        old_fn = getattr(module, "hc_split_sinkhorn", None)
        fn = _rewrite_function_source(
            module,
            "hc_split_sinkhorn",
            [
                (
                    'if mixes.device.type == "cuda" and eps == 1e-6 and hc_mult >= 1:',
                    'if mixes.device.type in ("cuda", "musa") and eps == 1e-6 and hc_mult >= 1:',
                )
            ],
        )
        if fn is not None:
            _rebind_flag_gems(flag_gems, module, "hc_split_sinkhorn", fn)
            if old_fn is not None:
                _mthreads_rebound_functions.append((old_fn, fn))
            try:
                dep = importlib.import_module("flag_gems.deprecated.mhc")
                dep.hc_split_sinkhorn = fn
                importlib.import_module("flag_gems.deprecated").hc_split_sinkhorn = fn
            except Exception:
                pass
            applied.append("flag_gems.deprecated.mhc.hc_split_sinkhorn")
    return applied


def _patch_mthreads_fp64() -> list:
    """Fallback fp64 clamp/norm on MUSA where MUDNN has no fp64 kernel."""
    import torch

    applied = []

    def _cpu_fp64(fn, tensor, *args, **kwargs):
        result = fn(tensor.cpu(), *args, **kwargs)
        if isinstance(result, torch.Tensor):
            return result.to(tensor.device)
        return result

    original_clamp = getattr(torch, "clamp", None)
    if original_clamp is not None and not getattr(
        original_clamp, "_zl_mthreads_fp64", False
    ):
        def clamp(input, *args, **kwargs):
            if (
                isinstance(input, torch.Tensor)
                and input.device.type == "musa"
                and input.dtype == torch.float64
            ):
                return _cpu_fp64(original_clamp, input, *args, **kwargs)
            return original_clamp(input, *args, **kwargs)

        clamp._zl_mthreads_fp64 = True
        clamp.__name__ = "clamp"
        torch.clamp = clamp
        applied.append("torch.clamp(fp64)")

    for method_name in ("clamp_", "clamp"):
        original_method = getattr(torch.Tensor, method_name, None)
        if original_method is None or getattr(
            original_method, "_zl_mthreads_fp64", False
        ):
            continue

        def method(self, *args, __orig=original_method, __name=method_name, **kwargs):
            if self.device.type == "musa" and self.dtype == torch.float64:
                tmp = self.cpu()
                result = __orig(tmp, *args, **kwargs)
                if __name == "clamp_":
                    self.copy_(tmp)
                    return self
                return result.to(self.device)
            return __orig(self, *args, **kwargs)

        method._zl_mthreads_fp64 = True
        method.__name__ = method_name
        setattr(torch.Tensor, method_name, method)
        applied.append(f"Tensor.{method_name}(fp64)")

    original_norm = getattr(torch, "norm", None)
    if original_norm is not None and not getattr(
        original_norm, "_zl_mthreads_fp64", False
    ):
        def norm(input, *args, **kwargs):
            if (
                isinstance(input, torch.Tensor)
                and input.device.type == "musa"
                and input.dtype == torch.float64
            ):
                return _cpu_fp64(original_norm, input, *args, **kwargs)
            return original_norm(input, *args, **kwargs)

        norm._zl_mthreads_fp64 = True
        norm.__name__ = "norm"
        torch.norm = norm
        applied.append("torch.norm(fp64)")
    return applied


def _patch_mthreads_ctc_fp64(flag_gems) -> list:
    """Route fp64 CTC loss forward/backward to FlagGems on MUSA."""
    import torch

    if getattr(_patch_mthreads_ctc_fp64, "_done", False):
        return []
    namespace = getattr(torch.ops, "aten", None)
    if namespace is None:
        return []
    original_fwd = getattr(namespace, "_ctc_loss", None)
    original_bwd = getattr(namespace, "_ctc_loss_backward", None)
    if original_fwd is None or original_bwd is None:
        return []

    def _is_fp64(tensor):
        return (
            isinstance(tensor, torch.Tensor)
            and tensor.device.type == "musa"
            and tensor.dtype == torch.float64
        )

    def ctc_loss(
        log_probs, targets, input_lengths, target_lengths, blank=0,
        zero_infinity=False,
    ):
        if _is_fp64(log_probs):
            return flag_gems._ctc_loss(
                log_probs, targets, input_lengths, target_lengths, blank,
                zero_infinity,
            )
        return original_fwd(
            log_probs, targets, input_lengths, target_lengths, blank,
            zero_infinity,
        )

    def ctc_loss_out(
        log_probs, targets, input_lengths, target_lengths, blank=0,
        zero_infinity=False, *, out0=None, out1=None,
    ):
        if _is_fp64(log_probs):
            return flag_gems._ctc_loss_out(
                log_probs, targets, input_lengths, target_lengths, blank,
                zero_infinity, out0=out0, out1=out1,
            )
        return original_fwd.out(
            log_probs, targets, input_lengths, target_lengths, blank,
            zero_infinity, out0=out0, out1=out1,
        )

    def ctc_loss_backward(
        grad, log_probs, targets, input_lengths, target_lengths,
        neg_log_likelihood, log_alpha, blank, zero_infinity=False,
    ):
        if _is_fp64(log_probs):
            return flag_gems._ctc_loss_backward(
                grad, log_probs, targets, input_lengths, target_lengths,
                neg_log_likelihood, log_alpha, blank, zero_infinity,
            )
        return original_bwd(
            grad, log_probs, targets, input_lengths, target_lengths,
            neg_log_likelihood, log_alpha, blank, zero_infinity,
        )

    def ctc_loss_backward_out(
        grad, log_probs, targets, input_lengths, target_lengths,
        neg_log_likelihood, log_alpha, blank, zero_infinity=False, *,
        out=None,
    ):
        if _is_fp64(log_probs):
            return flag_gems._ctc_loss_backward_out(
                grad, log_probs, targets, input_lengths, target_lengths,
                neg_log_likelihood, log_alpha, blank, zero_infinity, out=out,
            )
        return original_bwd.out(
            grad, log_probs, targets, input_lengths, target_lengths,
            neg_log_likelihood, log_alpha, blank, zero_infinity, out=out,
        )

    ctc_loss.out = ctc_loss_out
    ctc_loss_backward.out = ctc_loss_backward_out
    namespace._ctc_loss = ctc_loss
    namespace._ctc_loss_backward = ctc_loss_backward
    _patch_mthreads_ctc_fp64._done = True
    return ["aten::_ctc_loss/_ctc_loss_backward(fp64)->flag_gems"]


def _patch_mthreads_sparse_constructors(flag_gems) -> list:
    """Let FlagGems sparse constructors assemble on MUSA without get_kernel."""
    import torch

    applied = []

    class _CompressedShim:
        def call_boxed(self, keyset, compressed, plain, values, size, **kwargs):
            return torch.ops.aten._sparse_compressed_tensor_unsafe.default(
                compressed, plain, values, size, **kwargs
            )

    for module_name in (
        "flag_gems.ops.sparse_compressed_tensor_unsafe",
        "flag_gems.ops.sparse_csr_tensor_unsafe",
    ):
        try:
            module = importlib.import_module(module_name)
        except Exception:
            continue
        if getattr(module, "_NATIVE_COMPRESSED_UNSAFE", None) is None:
            module._NATIVE_COMPRESSED_UNSAFE = _CompressedShim()
            module._DEVICE_KEYSET = None
            applied.append(f"{module_name}._NATIVE_COMPRESSED_UNSAFE")

    try:
        module = importlib.import_module(
            "flag_gems.ops.sparse_coo_tensor_with_dims_and_tensors"
        )
    except Exception:
        module = None
    if module is not None and getattr(
        module, "_NATIVE_WITH_TENSORS", None
    ) is None:
        class _CooShim:
            def call_boxed(
                self, keyset, sparse_dim, dense_dim, size, indices, values,
                **kwargs,
            ):
                is_coalesced = kwargs.get("is_coalesced")
                return torch.sparse_coo_tensor(
                    indices,
                    values,
                    tuple(size),
                    dtype=kwargs.get("dtype"),
                    device=kwargs.get("device"),
                    is_coalesced=bool(is_coalesced)
                    if is_coalesced is not None
                    else False,
                )

        module._NATIVE_WITH_TENSORS = _CooShim()
        module._SPARSE_KEY_SET = None
        module.HAS_NATIVE_SPARSE_COO_CONSTRUCTOR = True
        applied.append(
            "flag_gems.ops.sparse_coo_tensor_with_dims_and_tensors._NATIVE_WITH_TENSORS"
        )

    def _translate_device(device):
        if isinstance(device, str) and (
            device == "cuda" or device.startswith("cuda:")
        ):
            return "musa" + device[4:]
        if isinstance(device, torch.device) and device.type == "cuda":
            return torch.device("musa", device.index)
        return device

    try:
        module = importlib.import_module(
            "flag_gems.ops.sparse_compressed_tensor_with_dims"
        )
    except Exception:
        module = None
    if module is not None and getattr(module, "_NATIVE_WITH_DIMS", None) is None:
        orig = torch.ops.aten._sparse_compressed_tensor_with_dims

        class _WithDimsShim:
            def call_boxed(
                self, keyset, nnz, dense_dim, size, blocksize, index_dtype,
                **kwargs,
            ):
                if "device" in kwargs:
                    kwargs["device"] = _translate_device(kwargs["device"])
                if hasattr(orig, "default"):
                    return orig.default(
                        nnz, dense_dim, size, blocksize, index_dtype, **kwargs
                    )
                return orig(nnz, dense_dim, size, blocksize, index_dtype, **kwargs)

        module._NATIVE_WITH_DIMS = _WithDimsShim()
        module._DEVICE_KEYSET = None
        applied.append(
            "flag_gems.ops.sparse_compressed_tensor_with_dims._NATIVE_WITH_DIMS"
        )

    namespace = getattr(torch.ops, "aten", None)
    original_with_dims = (
        getattr(namespace, "_sparse_compressed_tensor_with_dims", None)
        if namespace is not None
        else None
    )
    if original_with_dims is not None and not getattr(
        original_with_dims, "_zl_mthreads_device", False
    ):
        def with_dims_wrapper(*args, __orig=original_with_dims, **kwargs):
            if "device" in kwargs:
                kwargs["device"] = _translate_device(kwargs["device"])
            return __orig(*args, **kwargs)

        with_dims_wrapper._zl_mthreads_device = True
        with_dims_wrapper.__name__ = "_sparse_compressed_tensor_with_dims"
        namespace._sparse_compressed_tensor_with_dims = with_dims_wrapper
        applied.append("aten::_sparse_compressed_tensor_with_dims(cuda->musa)")
    return applied


def _patch_mthreads_sparse_out() -> list:
    """Avoid sparse _copy_from in FlagGems out-variants on MUSA."""
    applied = []
    try:
        module = importlib.import_module("flag_gems.ops.sparse_sampled_addmm")
    except Exception:
        module = None
    if module is not None:
        fn = _rewrite_function_source(
            module,
            "_sparse_sampled_addmm_impl",
            [
                (
                    "out.copy_(_broadcast_sparse_csr(input, out_shape))",
                    "out.values().copy_(_broadcast_sparse_csr(input, out_shape).values())",
                )
            ],
        )
        if fn is not None:
            applied.append("flag_gems.ops.sparse_sampled_addmm out copy")
    try:
        module = importlib.import_module("flag_gems.ops.sspaddmm")
    except Exception:
        module = None
    if module is not None:
        fn = _rewrite_function_source(
            module,
            "_sspaddmm_impl",
            [("out.copy_(result)", "out.data = result")],
        )
        if fn is not None:
            applied.append("flag_gems.ops.sspaddmm out copy")
    return applied


class _MThreadsOpPacketProxy:
    """Proxy an aten OpOverloadPacket while routing direct calls on MUSA.

    Benchmarks call some ops directly (input builders, backward) and others
    through overload attributes such as ``.default``/``.out``.  Keep the
    original packet's attributes and schema, intercept direct calls, and let
    callers override specific overloads (for example ``.out``).
    """

    def __init__(self, packet, wrapper):
        self._packet = packet
        self._wrapper = wrapper

    def __call__(self, *args, **kwargs):
        return self._wrapper(*args, **kwargs)

    def __getattr__(self, name):
        return getattr(self._packet, name)


def _patch_mthreads_missing_native(flag_gems) -> list:
    """Route native-only aten/cudnn entry points to FlagGems on MUSA."""
    import torch

    applied = []
    namespace = getattr(torch.ops, "aten", None)
    if namespace is None:
        return applied

    for name in ("hash_tensor", "_fused_rms_norm_backward"):
        if getattr(namespace, name, None) is not None:
            continue
        fn = getattr(flag_gems, name, None)
        if fn is None:
            try:
                ops_pkg = importlib.import_module("flag_gems.ops")
                fn = getattr(ops_pkg, name, None)
            except Exception:
                fn = None
        if fn is not None:
            setattr(namespace, name, fn)
            applied.append(f"aten::{name}->flag_gems")

    def _has_musa_tensor(value):
        if isinstance(value, torch.Tensor):
            return value.device.type == "musa"
        if isinstance(value, (list, tuple)):
            return any(_has_musa_tensor(v) for v in value)
        return False

    def _wrap_native_op(name, fallback, out_fallback=None):
        original = getattr(namespace, name, None)
        if original is None or getattr(original, "_zl_mthreads_native", False):
            return None

        def wrapper(*args, __orig=original, __fallback=fallback, **kwargs):
            if args and _has_musa_tensor(args[0]):
                return __fallback(*args, **kwargs)
            return __orig(*args, **kwargs)

        wrapper._zl_mthreads_native = True
        wrapper.__name__ = name
        proxy = _MThreadsOpPacketProxy(original, wrapper)
        proxy._zl_mthreads_native = True
        if out_fallback is not None:
            def wrapper_out(*args, __fallback=out_fallback, **kwargs):
                return __fallback(*args, **kwargs)

            wrapper_out.__name__ = f"{name}.out"
            proxy.out = wrapper_out
        setattr(namespace, name, proxy)
        return proxy

    for name, attr, out_attr in (
        ("_cudnn_rnn", "cudnn_rnn", None),
        ("_cudnn_rnn_backward", "cudnn_rnn_backward", None),
        (
            "_cudnn_rnn_flatten_weight",
            "cudnn_rnn_flatten_weight",
            "cudnn_rnn_flatten_weight_out",
        ),
    ):
        fn = getattr(flag_gems, attr, None)
        if fn is None:
            continue
        out_fn = getattr(flag_gems, out_attr, None) if out_attr else None
        if _wrap_native_op(name, fn, out_fn) is not None:
            applied.append(f"aten::{name}->flag_gems")

    original_conv = getattr(torch, "cudnn_convolution", None)
    conv_fallback = getattr(flag_gems, "cudnn_convolution", None)
    if (
        original_conv is not None
        and conv_fallback is not None
        and not getattr(original_conv, "_zl_mthreads_native", False)
    ):
        def cudnn_convolution(
            input, weight, padding, stride, dilation, groups, benchmark,
            deterministic, allow_tf32,
        ):
            if _has_musa_tensor(input):
                return conv_fallback(
                    input, weight, padding, stride, dilation, groups,
                    benchmark, deterministic, allow_tf32,
                )
            return original_conv(
                input, weight, padding, stride, dilation, groups, benchmark,
                deterministic, allow_tf32,
            )

        cudnn_convolution._zl_mthreads_native = True
        cudnn_convolution.__name__ = "cudnn_convolution"
        torch.cudnn_convolution = cudnn_convolution
        applied.append("torch.cudnn_convolution->flag_gems")
    return applied


def _patch_mthreads_missing_forward(flag_gems) -> list:
    """Route slow-convolution forward ops missing on MUSA to FlagGems."""
    import torch

    namespace = getattr(torch.ops, "aten", None)
    if namespace is None:
        return []
    applied = []
    for name in (
        "slow_conv_dilated2d",
        "slow_conv_dilated3d",
        "slow_conv_transpose2d",
        "slow_conv_transpose3d",
    ):
        original = getattr(namespace, name, None)
        fn = getattr(flag_gems, name, None)
        if original is None or fn is None or getattr(
            original, "_zl_mthreads_forward", False
        ):
            continue

        def wrapper(*args, __orig=original, __fn=fn, **kwargs):
            if args and isinstance(args[0], torch.Tensor) and (
                args[0].device.type == "musa"
            ):
                return __fn(*args, **kwargs)
            return __orig(*args, **kwargs)

        wrapper._zl_mthreads_forward = True
        wrapper.__name__ = name
        proxy = _MThreadsOpPacketProxy(original, wrapper)
        proxy._zl_mthreads_forward = True
        setattr(namespace, name, proxy)
        applied.append(f"aten::{name}->flag_gems")
    return applied


def _patch_mthreads_histogram(flag_gems) -> list:
    """Use FlagGems' bucketize inside histogram for float64 on MTT."""
    try:
        module = importlib.import_module("flag_gems.ops.histogram")
        import torch
    except Exception:
        return []
    if getattr(module, "_zl_mthreads_histogram", False):
        return []

    class _TorchProxy:
        def __init__(self, real, bucketize):
            self._real = real
            self.bucketize = bucketize

        def __getattr__(self, name):
            return getattr(self._real, name)

    module.torch = _TorchProxy(torch, flag_gems.bucketize)
    module._zl_mthreads_histogram = True
    return ["flag_gems.ops.histogram.bucketize"]


def _patch_mthreads_quantize() -> list:
    """Support qint32 torch.quantize_per_tensor on MTT."""
    import torch

    original = getattr(torch, "quantize_per_tensor", None)
    if original is None or getattr(original, "_zl_mthreads_qint32", False):
        return []

    def quantize_per_tensor(input, scale, zero_point, dtype):
        if (
            isinstance(input, torch.Tensor)
            and input.device.type == "musa"
            and dtype == torch.qint32
            and not torch.is_tensor(scale)
            and not torch.is_tensor(zero_point)
        ):
            q = torch.round(input.float() / float(scale)) + int(zero_point)
            q = torch.clamp(q, -2147483648, 2147483647).to(torch.int32)
            return torch._make_per_tensor_quantized_tensor(
                q, float(scale), int(zero_point)
            )
        return original(input, scale, zero_point, dtype)

    quantize_per_tensor._zl_mthreads_qint32 = True
    quantize_per_tensor.__name__ = "quantize_per_tensor"
    quantize_per_tensor.__doc__ = getattr(original, "__doc__", None)
    torch.quantize_per_tensor = quantize_per_tensor
    return ["torch.quantize_per_tensor(qint32)"]


def _patch_mthreads_coalesce(flag_gems) -> list:
    """Avoid the missing sparse _copy_from kernel in _coalesce's out path."""
    try:
        module = importlib.import_module("flag_gems.ops._coalesce")
        import torch
    except Exception:
        return []
    if getattr(module, "_zl_mthreads_coalesce", False):
        return []

    original = getattr(module, "_coalesce", None)
    if original is None:
        return []

    def coalesce(self, *, out=None):
        if out is None:
            return original(self)
        res = original(self)
        if not isinstance(out, torch.Tensor) or out.layout != torch.sparse_coo:
            raise RuntimeError(
                "copy_() between dense and sparse Tensors is not implemented"
            )
        if out.dtype != res.dtype:
            raise RuntimeError(
                f"Expected out tensor to have dtype {res.dtype}, "
                f"but got {out.dtype} instead"
            )
        if tuple(out.shape) != tuple(res.shape):
            raise NotImplementedError(
                "Could not run 'aten::resize_' with arguments from the "
                "'SparseCUDA' backend."
            )
        out.data = res
        out._coalesced_(True)
        return out

    coalesce.__name__ = "_coalesce"
    coalesce.__doc__ = getattr(original, "__doc__", None)
    coalesce._zl_vendor_fn = original
    module._coalesce = coalesce
    module._coalesce_out = coalesce
    flag_gems._coalesce = coalesce
    flag_gems._coalesce_out = coalesce
    _replace_config_entry(flag_gems, "_coalesce", coalesce)
    _replace_config_entry(flag_gems, "_coalesce_out", coalesce)
    module._zl_mthreads_coalesce = True
    return ["flag_gems._coalesce(out=)"]


def _patch_mthreads_flash_attention() -> list:
    """Install the MTT attention configs dropped by flash_kernel.keep()."""
    try:
        module = importlib.import_module("flag_gems.ops.flash_kernel")
        from flag_gems import runtime
    except Exception:
        return []
    if getattr(module, "_zl_mthreads_attention", False):
        return []
    entry = getattr(module, "flash_fwd_kernel", None)
    autotuner = getattr(entry, "fn", None)
    configs = getattr(autotuner, "configs", None)
    if configs is not None and not any(
        "BLOCK_M" in getattr(cfg, "kwargs", {}) for cfg in configs
    ):
        tuned = list(runtime.get_tuned_config("attention"))
        if tuned:
            autotuner.configs = tuned
            module._zl_mthreads_attention = True
            return ["flag_gems.ops.flash_kernel.flash_fwd_kernel.configs"]
    module._zl_mthreads_attention = True
    return []


def _patch_mthreads_embedding_bag(flag_gems) -> list:
    """Route non-float32 aten::_embedding_bag calls to FlagGems on MTT."""
    import torch

    namespace = getattr(torch.ops, "aten", None)
    original = getattr(namespace, "_embedding_bag", None) if namespace else None
    if original is None or getattr(original, "_zl_mthreads_embedding_bag", False):
        return []

    def _embedding_bag(weight, *args, **kwargs):
        if (
            isinstance(weight, torch.Tensor)
            and weight.device.type == "musa"
            and weight.dtype != torch.float32
        ):
            return flag_gems._embedding_bag(weight, *args, **kwargs)
        return original(weight, *args, **kwargs)

    proxy = _MThreadsOpPacketProxy(original, _embedding_bag)
    proxy.default = _embedding_bag
    proxy._zl_mthreads_embedding_bag = True
    namespace._embedding_bag = proxy
    return ["torch.ops.aten._embedding_bag(non-fp32)"]


def _rewrite_custom_op_source(module, opdef, func_name, replacements):
    """Recompile a torch.library custom_op backend function in place."""
    import inspect
    import textwrap
    import types

    def find_cell(fn):
        closure = getattr(fn, "__closure__", None)
        if not closure:
            return None
        for cell in closure:
            try:
                value = cell.cell_contents
            except ValueError:
                continue
            if isinstance(value, types.FunctionType):
                if value.__name__ == func_name:
                    return cell
                found = find_cell(value)
                if found is not None:
                    return found
        return None

    wrapper = opdef._backend_fns.get(None)
    if wrapper is None:
        return None
    cell = find_cell(wrapper)
    if cell is None:
        return None
    target = cell.cell_contents
    try:
        src = textwrap.dedent(inspect.getsource(target))
    except Exception:
        return None
    lines = src.splitlines()
    while lines and not lines[0].lstrip().startswith("def "):
        lines.pop(0)
    src = "\n".join(lines)
    for old, new in replacements:
        if old not in src:
            return None
        src = src.replace(old, new)
    namespace = dict(module.__dict__)
    try:
        exec(compile(src, inspect.getsourcefile(target), "exec"), namespace)
    except Exception:
        return None
    new_fn = namespace.get(func_name)
    if new_fn is None:
        return None
    cell.cell_contents = new_fn
    return new_fn


def _patch_vllm_cuda_checks() -> list:
    """Relax remaining FlagGems-vllm CUDA-only checks for MUSA tensors."""
    applied = []
    targets = (
        (
            "flaggems_vllm.ops.concat_mla_q",
            "_validate_inputs",
            [('if q_out.device.type != "cuda":',
              'if q_out.device.type not in ("cuda", "musa"):')],
        ),
        (
            "flaggems_vllm.ops.topk_sigmoid",
            "_launch_topk_routing",
            [('if gating_output.device.type != "cuda":',
              'if gating_output.device.type not in ("cuda", "musa"):')],
        ),
        (
            "flaggems_vllm.ops.minimax_m3_sparse_attn",
            "_check_common",
            [('if q.device.type != "cuda":',
              'if q.device.type not in ("cuda", "musa"):')],
        ),
    )
    for module_name, func_name, replacements in targets:
        module = sys.modules.get(module_name)
        if module is None:
            try:
                module = importlib.import_module(module_name)
            except Exception:
                continue
        if _rewrite_function_source(module, func_name, replacements) is not None:
            applied.append(f"{module_name}.{func_name}")
    module_name = "flaggems_vllm.ops.fused_minimax_m3_qknorm_rope_kv_insert"
    module = sys.modules.get(module_name)
    if module is None:
        try:
            module = importlib.import_module(module_name)
        except Exception:
            module = None
    if module is not None:
        opdef = getattr(module, "_fused_minimax_m3_op", None)
        if opdef is not None and hasattr(opdef, "_backend_fns"):
            if _rewrite_custom_op_source(
                module,
                opdef,
                "_fused_minimax_m3_op",
                [
                    (
                        'if qkv.device.type != "cuda" or qkv.dtype != torch.bfloat16:',
                        'if qkv.device.type not in ("cuda", "musa") or qkv.dtype != torch.bfloat16:',
                    )
                ],
            ) is not None:
                applied.append(f"{module_name}._fused_minimax_m3_op")
    return applied


def _mthreads_paged_mqa_schedule(lens, block_kv, num_mps):
    """Build MATE paged MQA logits metadata rows for any batch size.

    The installed deep_gemm/mate metadata kernel rejects batches larger than
    128, while the paged MQA logits kernel itself handles them.  Its schedule
    splits each batch into ``ceil(context_len / (4 * block_kv))`` work units
    across the SMs, assigning the remainder to the first SMs, and stores each
    SM's starting ``(batch, tile)`` position followed by a ``(B, 0)`` end row.
    """
    import bisect

    tiles = [max(0, (int(c) + 4 * block_kv - 1) // (4 * block_kv)) for c in lens]
    total = sum(tiles)
    base, rem = divmod(total, num_mps)
    starts = []
    ends = []
    acc = 0
    for count in tiles:
        starts.append(acc)
        acc += count
        ends.append(acc)
    rows = []
    for sm in range(num_mps):
        work = sm * base + min(sm, rem)
        if work >= total:
            rows.append([len(tiles), 0])
        else:
            batch = bisect.bisect_right(ends, work)
            rows.append([batch, work - starts[batch]])
    rows.append([len(tiles), 0])
    return rows


def _mthreads_identity_sf_layout(sf, *args, **kwargs):
    """MATE's gemm_fp8_nt_groupwise consumes the plain block-scale layout."""
    return sf


def _patch_mthreads_deep_gemm() -> list:
    """Fill deep_gemm/mate API gaps used by vLLM FP8 benchmarks on MTT."""
    try:
        dg = importlib.import_module("deep_gemm")
    except Exception:
        return []
    applied = []
    if not hasattr(dg, "transform_sf_into_required_layout"):
        dg.transform_sf_into_required_layout = _mthreads_identity_sf_layout
        applied.append("deep_gemm.transform_sf_into_required_layout")
    if not hasattr(dg, "fp8_fp4_paged_mqa_logits"):
        def fp8_fp4_paged_mqa_logits(
            q,
            kv_cache,
            weights,
            context_lens,
            block_tables,
            schedule_metadata,
            max_model_len,
            clean_logits=False,
        ):
            q_values, q_scale = q
            if q_scale is not None:
                raise NotImplementedError(
                    "FP4 paged MQA logits requires a newer deep_gemm"
                )
            return dg.fp8_paged_mqa_logits(
                q_values,
                kv_cache,
                weights,
                context_lens,
                block_tables,
                schedule_metadata,
                max_model_len,
                clean_logits,
            )

        fp8_fp4_paged_mqa_logits._zl_mthreads = True
        dg.fp8_fp4_paged_mqa_logits = fp8_fp4_paged_mqa_logits
        applied.append("deep_gemm.fp8_fp4_paged_mqa_logits")
    original_metadata = getattr(dg, "get_paged_mqa_logits_metadata", None)
    if original_metadata is not None and not getattr(
        original_metadata, "_zl_mthreads", False
    ):
        def get_paged_mqa_logits_metadata(context_lens, block_kv, num_mps=0):
            try:
                return original_metadata(context_lens, block_kv, num_mps)
            except RuntimeError as exc:
                if "Unsupported batch size" not in str(exc):
                    raise
            import torch

            if num_mps <= 0:
                try:
                    import torch_musa  # noqa: F401

                    props = torch.musa.get_device_properties(context_lens.device)
                except Exception:
                    props = torch.cuda.get_device_properties(context_lens.device)
                num_mps = props.multi_processor_count
            if context_lens.dim() == 2:
                lens = context_lens[:, -1]
            else:
                lens = context_lens
            rows = _mthreads_paged_mqa_schedule(
                lens.detach().cpu().tolist(), block_kv, num_mps
            )
            return torch.tensor(rows, dtype=torch.int32, device=context_lens.device)

        get_paged_mqa_logits_metadata._zl_mthreads = True
        get_paged_mqa_logits_metadata.__name__ = "get_paged_mqa_logits_metadata"
        get_paged_mqa_logits_metadata.__doc__ = getattr(
            original_metadata, "__doc__", None
        )
        dg.get_paged_mqa_logits_metadata = get_paged_mqa_logits_metadata
        applied.append("deep_gemm.get_paged_mqa_logits_metadata(batch>128)")
    vllm_dg = sys.modules.get("vllm.utils.deep_gemm")
    if vllm_dg is not None:
        lazy = getattr(vllm_dg, "_lazy_init", None)
        if (
            lazy is not None
            and getattr(vllm_dg, "_get_paged_mqa_logits_metadata_impl", None) is None
        ):
            try:
                lazy()
            except Exception:
                pass
        if getattr(vllm_dg, "_transform_sf_into_required_layout_impl", None) is None:
            vllm_dg._transform_sf_into_required_layout_impl = (
                dg.transform_sf_into_required_layout
            )
            applied.append("vllm.utils.deep_gemm.transform_sf_into_required_layout")
        if getattr(vllm_dg, "_fp8_fp4_paged_mqa_logits_impl", None) is None:
            vllm_dg._fp8_fp4_paged_mqa_logits_impl = dg.fp8_fp4_paged_mqa_logits
            applied.append("vllm.utils.deep_gemm.fp8_fp4_paged_mqa_logits")
        metadata_impl = getattr(
            vllm_dg, "_get_paged_mqa_logits_metadata_impl", None
        )
        if metadata_impl is None or metadata_impl is original_metadata:
            vllm_dg._get_paged_mqa_logits_metadata_impl = (
                dg.get_paged_mqa_logits_metadata
            )
            applied.append("vllm.utils.deep_gemm.get_paged_mqa_logits_metadata")
    return applied


def _patch_mthreads_kernel_sources() -> list:
    """Fix MUSA llc lowering gaps in FlagGems Triton kernels."""
    applied = []
    targets = (
        (
            "flag_gems.ops.ge_",
            "_ge_contig_kernel",
            [("(a >= b).to(OT)", "tl.where(a >= b, 1.0, 0.0).to(OT)")],
        ),
        (
            "flag_gems.ops.ge_",
            "_ge_nd_kernel",
            [("(a >= b).to(OT)", "tl.where(a >= b, 1.0, 0.0).to(OT)")],
        ),
        (
            "flag_gems.ops.hypot",
            "_hypot_backward_kernel",
            [
                (
                    "product = (grad.to(tl.float64) * value.to(tl.float64))"
                    ".to(result.dtype)\n    derivative = product.to(tl.float64)"
                    " / result.to(tl.float64)",
                    "product = (grad.to(tl.float64) * value.to(tl.float64))"
                    ".to(tl.float32).to(result.dtype)\n    derivative = "
                    "product.to(tl.float32) / result.to(tl.float32)",
                )
            ],
        ),
        (
            "flag_gems.ops.foreach_maximum_backward",
            "foreach_maximum_backward_kernel",
            [("s = scalar_value.to(DT)", "s = scalar_value.to(tl.float32).to(DT)")],
        ),
        (
            "flag_gems.ops.batch_norm",
            "_bn_bwd_tile_kernel",
            [
                (
                    "for it in tl.static_range(NB_ITER):",
                    "for it in tl.range(0, NB_ITER, loop_unroll_factor=1):",
                )
            ],
        ),
    )
    for module_name, kernel_name, replacements in targets:
        key = (module_name, kernel_name)
        if key in _mthreads_patched_kernels:
            continue
        try:
            module = importlib.import_module(module_name)
        except Exception:
            continue
        entry = getattr(module, kernel_name, None)
        if entry is None:
            continue
        jf = getattr(entry, "jit_function", entry)
        update = getattr(jf, "_unsafe_update_src", None)
        src = getattr(jf, "src", None)
        if update is None or not isinstance(src, str):
            continue
        new_src = src
        for old, new in replacements:
            if old not in new_src:
                new_src = None
                break
            new_src = new_src.replace(old, new)
        if new_src is None:
            continue
        update(new_src)
        jf.hash = None
        caches = getattr(entry, "kernel_cache", None)
        if caches:
            for cache in caches:
                try:
                    cache.clear()
                except Exception:
                    pass
        _mthreads_patched_kernels.add(key)
        applied.append(f"{module_name}.{kernel_name}")
    return applied


def _patch_mthreads_triton_launch_options() -> list:
    """Drop the CUDA-only launch_pdl launch option on MUSA kernels."""
    try:
        from triton.runtime.jit import JITFunction
    except Exception:
        return []
    original = getattr(JITFunction, "run", None)
    if original is None or getattr(original, "_zl_mthreads_launch", False):
        return []

    def run(self, *args, grid, warmup, **kwargs):
        if "launch_pdl" in kwargs:
            names = {p.name for p in getattr(self, "params", ())}
            if "launch_pdl" not in names:
                kwargs.pop("launch_pdl")
        return original(self, *args, grid=grid, warmup=warmup, **kwargs)

    run._zl_mthreads_launch = True
    JITFunction.run = run
    return ["triton JITFunction.run launch_pdl"]


def _patch_vllm_module_checks(module) -> list:
    """Allow MUSA tensors through FlagGems-vllm's CUDA-only device checks."""
    import torch

    applied = []
    check = getattr(module, "_check", None)
    supports = getattr(module, "supports_fp32_router_gemm", None)
    if (
        check is not None
        and supports is not None
        and getattr(check, "__module__", "") == module.__name__
        and not getattr(check, "_zl_mthreads", False)
    ):
        def router_check(input, router_weight):
            if input.ndim != 2 or router_weight.ndim != 2:
                raise ValueError(
                    "FP32 router GEMM requires 2D input and router_weight"
                )
            if input.device.type not in ("cuda", "musa") or (
                router_weight.device != input.device
            ):
                raise ValueError(
                    "FP32 router input and weight must share a CUDA device"
                )
            if input.shape[1] != router_weight.shape[1]:
                raise ValueError(
                    "FP32 router input and weight hidden dimensions must match"
                )
            if not supports(
                input.shape[1],
                router_weight.shape[0],
                input.dtype,
                router_weight.dtype,
            ):
                raise NotImplementedError(
                    "FP32 router GEMM supports MiniMax-M3 [M,6144] input in "
                    "BF16/FP32 and [128,6144] FP32 weight"
                )
            if input.shape[0] > 32:
                raise NotImplementedError(
                    "FP32 router specialization supports M<=32"
                )

        router_check._zl_mthreads = True
        module._check = router_check
        applied.append("fp32_router_gemm._check")

    check_qkv = getattr(module, "_check_qkv", None)
    supports_attn = getattr(module, "supports_vit_attention", None)
    if (
        check_qkv is not None
        and supports_attn is not None
        and getattr(check_qkv, "__module__", "") == module.__name__
        and not getattr(check_qkv, "_zl_mthreads", False)
    ):
        def vit_check_qkv(q, k, v, dimensions):
            if q.device.type not in ("cuda", "musa"):
                raise NotImplementedError("ViT attention requires a CUDA device")
            if q.ndim != dimensions or k.ndim != dimensions or v.ndim != dimensions:
                raise ValueError(f"Q/K/V must all have {dimensions} dimensions")
            if q.dtype not in (torch.float16, torch.bfloat16):
                raise ValueError("ViT FlagGems attention requires FP16 or BF16 Q/K/V")
            if q.dtype != k.dtype or q.dtype != v.dtype:
                raise ValueError("Q/K/V dtypes must match")
            if q.device != k.device or q.device != v.device:
                raise ValueError("Q/K/V devices must match")
            if k.shape != v.shape or q.shape[-1] != k.shape[-1]:
                raise ValueError("K/V shapes and Q/K head dimensions must match")
            if not supports_attn(q.shape[-1], q.dtype):
                raise ValueError(
                    "ViT adapter supports validated head dimensions 64/80"
                )
            if k.shape[-2] <= 0 or q.shape[-2] % k.shape[-2]:
                raise ValueError("KV heads must divide Q heads")

        vit_check_qkv._zl_mthreads = True
        module._check_qkv = vit_check_qkv
        applied.append("vit_attention._check_qkv")
    return applied


def patch_mthreads_vllm_compat() -> list:
    """Bridge FlagGems-vllm MTT gaps once the package is imported."""
    if getattr(patch_mthreads_vllm_compat, "_done", False):
        return []
    vllm_pkg = sys.modules.get("flaggems_vllm")
    if vllm_pkg is None:
        return []
    patch_mthreads_vllm_compat._done = True
    applied = []
    original = getattr(vllm_pkg, "scaled_int8_quant", None)
    if original is not None and not getattr(original, "_zl_mthreads", False):
        def scaled_int8_quant(input, scale=None, azp=None, symmetric=True):
            return original(input, scale, azp, symmetric)

        scaled_int8_quant._zl_mthreads = True
        scaled_int8_quant.__name__ = "scaled_int8_quant"
        scaled_int8_quant.__doc__ = getattr(original, "__doc__", None)
        vllm_pkg.scaled_int8_quant = scaled_int8_quant
        applied.append("flaggems_vllm.scaled_int8_quant defaults")
    for name in ("fp32_router_gemm", "vit_attention"):
        module = sys.modules.get(f"flaggems_vllm.ops.{name}")
        if module is not None:
            applied.extend(_patch_vllm_module_checks(module))
    applied.extend(_patch_vllm_cuda_checks())
    return applied


def patch_mthreads_benchmark_module(module) -> list:
    """Fix benchmark cases that assume CUDA-only cases or fp32 embedding_bag."""
    applied = []
    key = id(module)
    if key in _mthreads_patched_modules:
        return applied
    cls = getattr(module, "LinalgLuOutBenchmark", None)
    if cls is not None and not getattr(cls, "_zl_mthreads_out_cases", False):
        def get_input_iter(self, dtype):
            import torch

            for inp_shape in self.shapes:
                inp_shape = tuple(inp_shape)
                m, n = inp_shape[-2], inp_shape[-1]
                k = min(m, n)
                batch_shape = inp_shape[:-2]
                inp = torch.randn(inp_shape, dtype=dtype, device=self.device)
                P = torch.empty(
                    (*batch_shape, m, m), dtype=dtype, device=inp.device
                )
                L = torch.empty(
                    (*batch_shape, m, k), dtype=dtype, device=inp.device
                )
                U = torch.empty(
                    (*batch_shape, k, n), dtype=dtype, device=inp.device
                )
                yield inp, {"out": (P, L, U)}

        get_input_iter._zl_mthreads_out_cases = True
        cls.get_input_iter = get_input_iter
        applied.append("LinalgLuOutBenchmark.pivot=True out case")

    cls = getattr(module, "LinalgLuFactorExOutBenchmark", None)
    if cls is not None and not getattr(cls, "_zl_mthreads_out_cases", False):
        def get_input_iter(self, dtype):
            import torch

            for inp_shape in self.shapes:
                inp_shape = tuple(inp_shape)
                k = min(inp_shape[-2], inp_shape[-1])
                batch_shape = inp_shape[:-2]
                inp = torch.randn(inp_shape, dtype=dtype, device=self.device)
                LU = torch.empty(inp.shape, dtype=dtype, device=inp.device)
                pivots = torch.empty(
                    (*batch_shape, k), dtype=torch.int32, device=inp.device
                )
                info = torch.empty(
                    batch_shape, dtype=torch.int32, device=inp.device
                )
                yield inp, {"out": (LU, pivots, info)}

        get_input_iter._zl_mthreads_out_cases = True
        cls.get_input_iter = get_input_iter
        applied.append("LinalgLuFactorExOutBenchmark.pivot=True out case")

    for name in (
        "EmbeddingBagDenseBackwardBenchmark",
        "EmbeddingBagSparseBackwardBenchmark",
    ):
        cls = getattr(module, name, None)
        if cls is None or getattr(cls, "_zl_mthreads_use_gems", False):
            continue
        original = getattr(cls, "get_input_iter", None)
        if original is None:
            continue

        def get_input_iter(self, cur_dtype, __orig=original):
            import flag_gems

            with flag_gems.use_gems():
                return iter(list(__orig(self, cur_dtype)))

        get_input_iter._zl_mthreads_use_gems = True
        cls.get_input_iter = get_input_iter
        applied.append(f"{name}.get_input_iter under use_gems")

    if _mthreads_rebound_functions:
        for name, value in list(vars(module).items()):
            for old_fn, new_fn in _mthreads_rebound_functions:
                if value is old_fn:
                    setattr(module, name, new_fn)
                    applied.append(f"module {name}")
                    break
    stem = getattr(module, "__name__", "").rsplit(".", 1)[-1]
    if stem == "test_weight_int4pack_mm" and getattr(
        module, "_ENFLAME", False
    ) is False:
        module._ENFLAME = True
        applied.append("test_weight_int4pack_mm skip_native")
    if stem == "test_indexer_k_quant_and_cache" and not getattr(
        module, "_zl_mthreads_native_wrap", False
    ):
        original_vendor_native = getattr(module, "_vendor_native", None)
        if original_vendor_native is not None:
            def _vendor_native(__orig=original_vendor_native):
                native = __orig()
                if native is None:
                    return None

                def native_wrapper(k, *args, **kwargs):
                    import torch

                    if isinstance(k, torch.Tensor) and k.dtype == torch.bfloat16:
                        raise NotImplementedError(
                            "vLLM indexer_k_quant_and_cache bfloat16 kernel "
                            "times out on MUSA"
                        )
                    return native(k, *args, **kwargs)

                return native_wrapper

            module._vendor_native = _vendor_native
            module._zl_mthreads_native_wrap = True
            applied.append("test_indexer_k_quant_and_cache bfloat16 native fallback")
    if stem == "test_flash_attn_varlen_func":
        try:
            import flag_gems
        except Exception:
            flag_gems = None
        if flag_gems is not None and "vllm.vllm_flash_attn" not in sys.modules:
            pkg = types.ModuleType("vllm.vllm_flash_attn")
            pkg.__path__ = []
            iface = types.ModuleType(
                "vllm.vllm_flash_attn.flash_attn_interface"
            )

            def _missing_flash_attn(*args, **kwargs):
                raise RuntimeError(
                    "vllm.vllm_flash_attn CUDA extensions are unavailable on MUSA"
                )

            iface.flash_attn_varlen_func = _missing_flash_attn
            sys.modules["vllm.vllm_flash_attn"] = pkg
            sys.modules[
                "vllm.vllm_flash_attn.flash_attn_interface"
            ] = iface
            try:
                vllm_pkg = sys.modules.get("vllm")
                if vllm_pkg is not None:
                    vllm_pkg.vllm_flash_attn = pkg
            except Exception:
                pass
            applied.append("vllm.vllm_flash_attn stub")
    _mthreads_patched_modules.add(key)
    return applied


def patch_mthreads_native_exclusions() -> bool:
    """Keep MTT ops that only delegate to native kernels out of use_gems()."""
    try:
        from benchmark import base
    except Exception:
        return False
    cls = base.Benchmark
    original = getattr(cls, "_cache_flush_exclusions", None)
    if original is None or getattr(original, "_zl_mthreads_patched", False):
        return False
    native_only = ("linalg_eigvals", "linalg_eigvals.out", "_linalg_eigvals")

    def exclusions(self):
        values = list(original(self))
        for name in native_only:
            if name not in values:
                values.append(name)
        return values

    exclusions._zl_mthreads_patched = True
    cls._cache_flush_exclusions = exclusions
    return True


def apply_mthreads_compat(flag_gems) -> list:
    """Route internal generic sort imports to FlagGems' MTT vendor sort."""
    global _patched_mthreads_sort
    applied = []
    for module_name, attr, vendor_attr in _MTHREADS_SORT_BINDINGS:
        vendor_fn = getattr(flag_gems, vendor_attr, None)
        if vendor_fn is None:
            continue
        try:
            module = importlib.import_module(module_name)
        except Exception:
            continue
        current = getattr(module, attr, None)
        if current is None or current is vendor_fn or getattr(current, "_zl_vendor_fn", None):
            continue

        def wrapper(*args, __fn=vendor_fn, **kwargs):
            return __fn(*args, **kwargs)

        wrapper.__name__ = getattr(current, "__name__", attr)
        wrapper.__doc__ = getattr(current, "__doc__", None)
        wrapper._zl_vendor_fn = vendor_fn
        setattr(module, attr, wrapper)
        applied.append(f"{module_name}.{attr}")
    applied.extend(_patch_mthreads_svd())
    applied.extend(_patch_mthreads_libdevice())
    applied.extend(_patch_mthreads_cholesky(flag_gems))
    applied.extend(_patch_mthreads_generic_sort())
    applied.extend(apply_mthreads_autograd_compat(flag_gems))
    applied.extend(_patch_mthreads_sparse())
    applied.extend(_patch_mthreads_histogram(flag_gems))
    applied.extend(_patch_mthreads_quantize())
    applied.extend(_patch_mthreads_coalesce(flag_gems))
    applied.extend(_patch_mthreads_flash_attention())
    applied.extend(_patch_mthreads_embedding_bag(flag_gems))
    applied.extend(_patch_mthreads_missing_forward(flag_gems))
    applied.extend(_patch_mthreads_missing_native(flag_gems))
    applied.extend(_patch_mthreads_triton_gaps())
    applied.extend(_patch_mthreads_kernel_sources())
    applied.extend(_patch_mthreads_triton_launch_options())
    applied.extend(_patch_mthreads_bincount())
    applied.extend(_patch_mthreads_nested())
    applied.extend(_patch_mthreads_lcm(flag_gems))
    applied.extend(_patch_mthreads_mhc(flag_gems))
    applied.extend(_patch_mthreads_fp64())
    applied.extend(_patch_mthreads_ctc_fp64(flag_gems))
    applied.extend(_patch_mthreads_sparse_constructors(flag_gems))
    applied.extend(_patch_mthreads_sparse_out())
    applied.extend(_patch_mthreads_deep_gemm())
    if patch_mthreads_native_exclusions():
        applied.append("benchmark base exclude: linalg_eigvals, _linalg_eigvals")
    _patched_mthreads_sort = True
    return applied


def patch_rnn_out_probe(module) -> bool:
    """Let the RNN flatten out benchmark probe fall back to FlagGems on PPU."""
    cls = getattr(module, "CudnnRnnFlattenWeightOutBenchmark", None)
    parent = getattr(module, "CudnnRnnFlattenWeightBenchmark", None)
    if cls is None or parent is None or getattr(cls, "_zl_ppu_probe_patched", False):
        return False

    def get_input_iter(self, cur_dtype):
        import torch
        import flag_gems

        for args in parent.get_input_iter(self, cur_dtype):
            weights = args[0]
            try:
                size = torch.ops.aten._cudnn_rnn_flatten_weight(
                    [w.clone() for w in weights], *args[1:]
                ).numel()
            except (NotImplementedError, RuntimeError) as exc:
                if not _is_acdnn_rnn_error(exc):
                    raise
                with flag_gems.use_gems():
                    size = torch.ops.aten._cudnn_rnn_flatten_weight(
                        [w.clone() for w in weights], *args[1:]
                    ).numel()
            out = torch.empty(size, dtype=weights[0].dtype, device=self.device)
            yield args + ({"out": out},)

    cls.get_input_iter = get_input_iter
    cls._zl_ppu_probe_patched = True
    return True


def patch_linalg_cholesky_exclusion() -> bool:
    """Keep PPU linalg_cholesky's native cholesky_ex delegation out of use_gems."""
    try:
        from benchmark import base
    except Exception:
        return False
    cls = base.Benchmark
    original = getattr(cls, "_cache_flush_exclusions", None)
    if original is None or getattr(original, "_zl_ppu_patched", False):
        return False

    def exclusions(self):
        values = list(original(self))
        if "linalg_cholesky_ex" not in values:
            values.append("linalg_cholesky_ex")
        return values

    exclusions._zl_ppu_patched = True
    cls._cache_flush_exclusions = exclusions
    return True


def pytest_collection_modifyitems(session, config, items):
    import backends

    if backends.current().vendor != "mthreads":
        return
    import pytest

    for item in items:
        params = getattr(getattr(item, "callspec", None), "params", {})
        if (
            params.get("family", "").startswith("dense-dropout")
            and "flash_attention_backward" in item.nodeid
        ):
            item.add_marker(
                pytest.mark.skip(
                    reason=(
                        "torch_musa 2.7 MuDNN FlashAttention forward does not "
                        "support dense dropout on S5000"
                    )
                )
            )
        stem = getattr(getattr(item, "path", None), "stem", "")
        reason = _MTT_SKIP_NATIVE_TESTS.get(stem)
        if reason is not None:
            for node in item.listchain():
                node.own_markers[:] = [
                    marker
                    for marker in node.own_markers
                    if marker.name != "skip_native"
                ]
            item.add_marker(
                pytest.mark.skip_native(vendors=["mthreads"], reason=reason)
            )


def pytest_configure(config):
    import backends

    backend = backends.current()
    if backend.vendor == "mthreads":
        try:
            import torchada  # noqa: F401
        except Exception as exc:
            _log(f"warning: torchada unavailable for MTT compatibility: {exc}")
        else:
            _log("MTT: enabled torchada CUDA compatibility layer")
        return
    if backend.vendor != "thead":
        return
    try:
        import torch
    except Exception as exc:
        _log(f"warning: torch unavailable for PPU compatibility: {exc}")
        return
    if apply_torch_compat(torch, backend.vendor):
        _log("PPU: disabled torch cuDNN RNN flatten (ACDNN rejects it)")


def pytest_runtest_setup(item):
    import backends

    vendor = backends.current().vendor
    if vendor == "mthreads":
        global _patched_mthreads_sort
        if not _patched_mthreads_sort and "mthreads" not in _reported:
            try:
                import flag_gems
            except Exception:
                flag_gems = None
            _reported.add("mthreads")
            if flag_gems is not None:
                applied = apply_mthreads_compat(flag_gems)
                if applied:
                    _log("MTT: vendor sort for " + ", ".join(applied))
        vllm_applied = patch_mthreads_vllm_compat()
        if vllm_applied:
            _log("MTT: vllm compat for " + ", ".join(vllm_applied))
        module = getattr(item, "module", None)
        if module is not None:
            extra = patch_mthreads_benchmark_module(module)
            if extra:
                _log("MTT: benchmark cases for " + ", ".join(extra))
        return
    if vendor != "thead":
        return
    global _patched_base
    if not _patched_base:
        _patched_base = True
        if patch_linalg_cholesky_exclusion():
            _log("PPU: excluded linalg_cholesky_ex from use_gems()")
    try:
        import flag_gems
    except Exception:
        flag_gems = None
    if flag_gems is not None and "autograd" not in _reported:
        applied = apply_autograd_compat(flag_gems)
        _reported.add("autograd")
        if applied:
            _log("PPU: generic autograd fallback for " + ", ".join(applied))
    module = getattr(item, "module", None)
    if module is not None and patch_rnn_out_probe(module):
        _log("PPU: enabled FlagGems fallback for the RNN flatten out probe")
