"""Fused operations for Muse Glimmer's fixed head and FFN sizes."""

import ctypes as C

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from linear import lib, ptrs

lib.qkv.argtypes = [C.c_void_p] * 8 + [C.c_int] * 2
lib.rms.argtypes = [C.c_void_p] * 5 + [C.c_float, C.c_int]
lib.qkv.restype = lib.rms.restype = None


def rms(x, w, eps=1e-5, skip=None):
    assert x.is_contiguous() and x.shape[1] == 6656
    y = torch.empty_like(x)
    lib.rms(*ptrs(y, x, w, skip), eps, len(x))
    return y


def heads(z, pos, rot, k, v, local):
    q = z.new_empty((len(z), 32, 128))
    lib.qkv(*ptrs(q, z, k, v, pos, *rot), len(z), int(local))
    return q


@triton.jit
def _gate(X, Z, Y, FFN: tl.constexpr, WIDTH: tl.constexpr, STRIDE: tl.constexpr):
    i = tl.program_id(0) * 256 + tl.arange(0, 256)
    off = i // WIDTH * STRIDE + i % WIDTH
    a = tl.load(X + (off if FFN else i)).to(tl.float32)
    b = tl.load(Z + off).to(tl.float32)
    # Match PyTorch FP32 exp and division before the BF16 conversion.
    if FFN:
        val = tl.div_rn(a, 1.0 + libdevice.exp(-a)) * b
    else:
        val = a * tl.div_rn(tl.full((256,), 1.0, tl.float32), 1.0 + libdevice.exp(-b))
    tl.store(Y + i, val)


def activate(x, z, ffn):
    y = torch.empty(x.shape, device=x.device, dtype=x.dtype)
    _gate[(x.numel() // 256,)](x, z, y, ffn, x.shape[1], z.stride(0), num_warps=2)
    return y
