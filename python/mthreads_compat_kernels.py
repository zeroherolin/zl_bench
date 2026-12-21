"""Triton kernel replacements for MTT (MUSA) compiler gaps.

Kept in a real module file because Triton's @jit decorator reads the source
through inspect.
"""

import triton
import triton.language as tl
from flag_gems.utils import pointwise_dynamic, tl_extra_shim


@triton.jit
def _lcm_ctz(x):
    return tl_extra_shim.ffs(x) - 1


@triton.jit
def binary_gcd(ax, ay, normal, MAX_ITERS: tl.constexpr):
    """Stein's binary GCD with a runtime loop for MUSA.

    FlagGems' lcm kernel unrolls MAX_ITERS (62/126) with ``tl.static_range``;
    the resulting MUSA kernel crashes with an illegal memory access on large
    int32 tensors.  A non-unrolled ``tl.range`` loop avoids that miscompile.
    """
    zero_ax = ax == 0
    zero_ay = ay == 0
    res = tl.where(zero_ax, ay, ax)
    both_nonzero = normal & (~zero_ax) & (~zero_ay)
    common = _lcm_ctz(tl.where(both_nonzero, ax | ay, 1))
    u = tl.where(both_nonzero, ax >> _lcm_ctz(tl.where(both_nonzero, ax, 1)), ax)
    v = ay
    active = both_nonzero
    for _ in tl.range(0, MAX_ITERS, loop_unroll_factor=1):
        v_shifted = tl.where(active, v >> _lcm_ctz(tl.where(active, v, 1)), v)
        swap = active & (u > v_shifted)
        small = tl.where(swap, v_shifted, u)
        large = tl.where(swap, u, v_shifted)
        u = tl.where(active, small, u)
        v = tl.where(active, large - small, v)
        active = active & (v != 0)
    return tl.where(both_nonzero, u << common, res)


@triton.jit
def trap_if(cond):
    """Device-side bounds assertion that compiles with FlagTree's MUSA lld.

    The upstream ``put`` kernels emit a PTX ``trap`` via inline asm, whose
    output-register constraint (``=r``) FlagTree's MUSA llc rejects.  Use the
    backend's device_assert lowering instead; the check remains active in the
    compiled kernel for valid-index benchmark inputs.
    """
    tl.device_assert(cond == 0, "index out of bounds")


@pointwise_dynamic(
    promotion_methods=[(0, "DEFAULT"), (0, "DEFAULT")],
    num_outputs=2,
)
@triton.jit
def frexp_func(x):
    """Bit-level frexp that avoids ``llvm.is.fpclass`` on MUSA.

    The upstream frexp kernel detects NaN with ``x != x``, which LLVM lowers
    to the ``llvm.is.fpclass`` intrinsic; FlagTree's MUSA lld then fails with
    ``relocation R_MTGPU_REL32_DWORD cannot be used against symbol
    'llvm.is.fpclass...'``.  Test the IEEE-754 bit patterns directly instead.
    """
    x_fp32 = x.to(tl.float32)
    bits = x_fp32.to(tl.int32, bitcast=True)
    abs_bits = bits & 0x7FFFFFFF
    is_nan = abs_bits > 0x7F800000
    is_inf = abs_bits == 0x7F800000
    is_zero = abs_bits == 0
    is_special = is_nan | is_inf | is_zero
    exp_bits = (bits >> 23) & 0xFF
    is_subnormal = exp_bits == 0
    abs_x = abs_bits.to(tl.float32, bitcast=True)
    scaled = tl.where(
        is_special, abs_x, abs_x * 85070591730234615865843651857942052864.0
    )
    scaled_bits = scaled.to(tl.int32, bitcast=True)
    scaled_exp_bits = (scaled_bits >> 23) & 0xFF
    scaled_mantissa_bits = (scaled_bits & ~(0xFF << 23)) | (126 << 23)
    mantissa_bits = tl.where(
        is_subnormal,
        scaled_mantissa_bits,
        (abs_bits & ~(0xFF << 23)) | (126 << 23),
    )
    exponent = tl.where(is_subnormal, scaled_exp_bits - 252, exp_bits - 126)
    abs_mantissa = mantissa_bits.to(tl.float32, bitcast=True)
    mantissa = tl.where(bits < 0, -abs_mantissa, abs_mantissa)
    mantissa = tl.where(is_special, x_fp32, mantissa)
    exponent = tl.where(is_special, 0, exponent)
    return mantissa.to(x.dtype), exponent
