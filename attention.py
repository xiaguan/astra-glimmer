import torch
import triton
import triton.language as tl


@triton.jit
def _partial(Q, K, V, P, L, O, PATH, DEPTHS, LOCAL: tl.constexpr, S: tl.constexpr):
    h = tl.program_id(1)
    i = tl.program_id(2)
    row = tl.program_id(0)
    Q += row * 4096
    L += row * S * 32
    O += row * S * 4096
    if PATH is not None:
        prefix = tl.load(P)
        end = prefix + tl.load(DEPTHS + row) + 1
    else:
        end = tl.load(P + row) + 1
    start = tl.maximum(0, end - 2048) if LOCAL else 0
    size = tl.cdiv(tl.cdiv(end - start, 32), S) * 32
    lo = start + i * size
    hi = tl.minimum(end, lo + size)
    d = tl.arange(0, 128)
    r = tl.arange(0, 16)
    q = tl.load(Q + (16 * h + r[:, None]) * 128 + d[None, :])
    mx = tl.full([16], -float("inf"), tl.float32)
    sm = tl.zeros([16], tl.float32)
    acc = tl.zeros([16, 128], tl.float32)
    for j in range(lo, hi, 32):
        t = j + tl.arange(0, 32)
        index = t
        if PATH is not None:  # noqa: SIM102 - Triton compile-time guard
            # Gather only this node's ancestors in logical time order.
            if j + 32 > prefix:
                valid = (t >= prefix) & (t < hi)
                col = tl.load(PATH + row * 16 + t - prefix, valid, 0)
                index = tl.where(valid, prefix + col, t)
        off = index[:, None] * 256 + h * 128 + d[None, :]
        k = tl.load(K + off, t[:, None] < hi, 0.0)
        z = tl.dot(q, tl.trans(k)) * (3.87 / 11.313708498984761 * 1.4426950408889634)
        z = tl.where(t[None, :] < hi, z, -float("inf"))
        new = tl.maximum(mx, tl.max(z, 1))
        a = tl.exp2(mx - new)
        p = tl.exp2(z - new[:, None])
        sm = sm * a + tl.sum(p, 1)
        v = tl.load(V + off, t[:, None] < hi, 0.0)
        acc = acc * a[:, None] + tl.dot(p.to(tl.bfloat16), v)
        mx = new
    idx = i * 32 + h * 16 + r
    tl.store(L + idx, mx + tl.log2(sm))
    tl.store(O + idx[:, None] * 128 + d[None, :], acc / tl.maximum(sm[:, None], 1.0))


@triton.jit
def _merge(L, O, Y, S: tl.constexpr):
    h = tl.program_id(0)
    row = tl.program_id(1)
    L += row * S * 32
    O += row * S * 4096
    Y += row * 4096
    idx = tl.arange(0, S) * 32 + h
    d = tl.arange(0, 128)
    a = tl.load(L + idx)
    w = tl.exp2(a - tl.max(a, 0))
    v = tl.load(O + idx[:, None] * 128 + d[None, :])
    tl.store(Y + h * 128 + d, tl.sum(w[:, None] * v, 0) / tl.sum(w, 0))


def decode(q, k, v, pos, local, tree=None):
    splits = 32 if local else 128
    l = torch.empty((len(q), splits, 32), device="cuda")
    o = torch.empty((len(q), splits, 32, 128), device="cuda")
    y = torch.empty_like(q)
    paths, depths = (tree.paths, tree.depths) if tree is not None else (None, None)
    _partial[(len(q), 2, splits)](
        q, k, v, pos, l, o, paths, depths, local, splits, num_warps=1, num_stages=1
    )
    _merge[(32, len(q))](l, o, y, splits)
    return y
