import ctypes as C
from pathlib import Path

import torch
import torch.nn.functional as F

lib = C.CDLL(str(Path(__file__).with_name("kernels.so")))
lib.linear.argtypes = [C.c_void_p] * 6 + [C.c_int] * 2
lib.pack.argtypes = [C.c_void_p] * 5 + [C.c_float, C.c_int, C.c_int]
lib.linear.restype = lib.pack.restype = None
lib.verify4.argtypes = lib.linear.argtypes
lib.verify4.restype = None
lib.project_fp4.argtypes = lib.linear.argtypes + [C.c_int]
lib.project_fp4.restype = None
lib.ffn_fp4.argtypes = [C.c_void_p] * 7 + [C.c_float] * 2 + [C.c_int] * 3
lib.ffn_fp4.restype = None
lib.verify8.argtypes = lib.linear.argtypes
lib.verify8.restype = None
bf = torch.bfloat16
fp8 = torch.float8_e4m3fn
fp4 = torch.float4_e2m1fn_x2


def ptrs(*ts):
    return [torch.cuda.current_stream().cuda_stream] + [
        t.data_ptr() if t is not None else None for t in ts
    ]


def tiled(s):
    # The vocabulary ends halfway through a 128-row scale tile.
    if pad := -len(s) % 128:
        s = torch.cat((s, s[:pad]))
    n, g = s.shape
    return (
        s.view(n // 128, 4, 32, g // 4, 4).permute(0, 3, 2, 1, 4).contiguous().flatten()
    )


class Linear:
    def __init__(self, get, names, mode):
        def join(key):
            return torch.cat([get(n + "." + key) for n in names])

        self.w = join("weight")
        self.s = join("weight_scale")
        self.n, k = self.w.shape
        self.k = k * 2
        scales = [get(n + ".weight_scale_2").item() for n in names]
        if (
            len(set(scales)) != 1
            or self.k not in (4096, 6656, 19968, 33280)
            or self.n % 64
            or self.s.shape != (self.n, self.k // 16)
            or self.w.dtype != torch.uint8
            or self.s.dtype != fp8
        ):
            raise ValueError(f"Unexpected NVFP4 layout for {names}")
        self.global_scale = scales[0]
        self.g = torch.full((self.n,), scales[0], device="cuda")
        self.mlp = False
        self.ffn_tiles = None
        if mode == "mlp":
            self.enable_fp4(get(names[0] + ".input_scale").item())

        if mode in ("attention", "head", "packed"):
            assert self.k in (4096, 6656, 33280)
            self.tiles = self.tile(self.w.view(torch.int64)), self.tile(self.s)

        if mode == "attention":
            self.dense = self.unpack()
            del self.w, self.s

    def tile(self, t):
        # A warp loads paired groups from rows r and r + 8, with 4
        # columns per row. Layout is identical for FP4x16 and its scale.
        return t.reshape(self.n // 16, 2, 8, -1, 4).permute(0, 3, 2, 4, 1).contiguous()

    def enable_fp4(self, scale):
        self.mlp = True
        self.gs = scale
        self.act_scale = torch.tensor([scale], device="cuda")
        self.weight_scale = self.g[:1]
        self.sw = tiled(self.s)
        if self.n <= 39936:
            # Reuse cuBLASLt weights for large prefills. Short blocks
            # need two rows and two K halves per lane (one uint4).
            w = self.w.view(torch.int32).view(self.n // 16, 2, 8, -1, 2, 4)
            s = self.s.view(torch.int32).view(self.n // 16, 2, 8, -1)
            self.ffn_tiles = (
                w.permute(0, 3, 2, 5, 4, 1).contiguous(),
                s.permute(0, 3, 2, 1).contiguous(),
            )
            self.alpha = self.global_scale * scale
        return self

    def unpack(self):
        if hasattr(self, "dense"):
            return self.dense
        out = torch.empty((self.n, self.k), device="cuda", dtype=bf)
        lib.linear(*ptrs(out, None, self.w, self.s, self.g), self.n, self.k)
        return out

    def __call__(self, x, verify=False):
        m = len(x)
        if (m == 1 or verify) and not self.mlp:
            assert 1 <= m <= 16 and x.is_contiguous()
            rows = 8 if m <= 8 else 16
            if m < rows:
                padded = x.new_empty((rows, self.k))
                padded[:m].copy_(x)
                x = padded
            out = x.new_empty((rows, self.n))
            lib.project_fp4(*ptrs(out, x, *self.tiles, self.g), self.n, self.k, rows)
            return out[:m]
        if not self.mlp:
            return x @ self.dense.T
        if m <= 16 and self.ffn_tiles is not None:
            assert x.is_contiguous()
            out = x.new_empty((16, self.n))
            a = x.new_empty((16, self.k // 2), dtype=torch.uint8)
            s = x.new_empty((16, self.k // 16), dtype=torch.uint8)
            lib.ffn_fp4(
                *ptrs(out, x, a, s, *self.ffn_tiles),
                self.gs,
                self.alpha,
                m,
                self.n,
                self.k,
            )
            return out[:m]
        rows = (m + 15) // 16 * 16
        a = torch.empty((rows, self.k // 2), device="cuda", dtype=fp4)
        s = torch.empty(
            ((rows + 127) // 128 * 128 * self.k // 16,), device="cuda", dtype=fp8
        )
        lib.pack(*ptrs(x, a, s, None), self.gs, m, self.k)
        recipe = [F.ScalingType.BlockWise1x16, F.ScalingType.TensorWise]
        order = [F.SwizzleType.SWIZZLE_32_4_4, F.SwizzleType.NO_SWIZZLE]
        return F.scaled_mm(
            a,
            self.w.view(fp4).T,
            [s, self.act_scale],
            recipe,
            [self.sw, self.weight_scale],
            recipe,
            order,
            order,
            output_dtype=bf,
        )[:m]
