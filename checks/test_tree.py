"""Check tree selection, cache compaction, attention and position-indexed sampling."""

import heapq

import torch

from attention import decode
from linear import bf, lib, ptrs
from sampling import Sampler
from tree import Tree


def check_tree(tree):
    scores = torch.randn(15, 16, 16, device="cuda").log_softmax(-1) - 0.1
    candidates = torch.arange(240, device="cuda").view(15, 16) + 1
    token = torch.zeros(1, dtype=torch.long, device="cuda")
    tree.rank(scores, candidates, token)
    scores = scores.tolist()
    todo = [(0, 0, -1, 0, [])]
    for i, (node, parent) in enumerate(zip(tree.ids.tolist(), tree.parents.tolist())):
        cost, expected, pred, rank, path = heapq.heappop(todo)
        assert (node, parent) == (expected, pred), (i, node, parent, expected, pred)
        assert tree.depths[i].item() == len(path)
        assert tree.paths[i].tolist() == path + [i] + [-1] * (15 - len(path))
        if len(path) < 15:
            for j, score in enumerate(scores[len(path)][rank]):
                heapq.heappush(
                    todo, (cost - score, 1 + len(path) * 16 + j, i, j, path + [i])
                )


def check_attention(tree):
    for n in (0, 19, 2046, 2097, 32765):
        for local in (True, False):
            q = torch.randn(16, 32, 128, device="cuda", dtype=bf)
            k, v = torch.randn(2, n + 16, 2, 128, device="cuda", dtype=bf)
            pos = torch.arange(n, n + 16, device="cuda")
            tree_out = decode(q, k, v, pos, local, tree)
            for j, depth in enumerate(tree.depths.tolist()):
                path = tree.paths[j, : depth + 1].long()
                ck, cv = (torch.cat([c[:n], c[path + n]]) for c in (k, v))
                ref = decode(q[j : j + 1], ck, cv, pos[depth : depth + 1], local)
                torch.testing.assert_close(tree_out[j], ref[0], rtol=0, atol=0)


def check_commit(tree):
    start, base = 8190, 6400
    target = torch.randn((104, start + 16, 2, 128), device="cuda", dtype=bf)
    draft = torch.randn((10, 4096, 8, 128), device="cuda", dtype=bf)
    banks = [p.data_ptr() for p in target]
    banks += [p.data_ptr() for kv in draft for p in kv.chunk(4, dim=1)]
    ptr = torch.tensor(banks, device="cuda")
    # Choose a non-contiguous path that crosses the draft ring boundary.
    path = torch.tensor(
        [0, 2, 4, 7, 9, 13, 15] + [-1] * 9, dtype=torch.int32, device="cuda"
    )
    offsets = torch.tensor(
        [base if i // 2 % 4 != 3 else 0 for i in range(104)], device="cuda"
    )
    origins = start - offsets[:, None]
    rows = torch.arange(104, device="cuda")[:, None]
    want_target = target[rows, origins + path[:7]]
    want_draft = draft[:, (start + path[:7]) % 4096]
    lib.commit_path(*ptrs(ptr, path), start, base, 7, len(banks))
    dest = torch.arange(7, device="cuda")
    assert torch.equal(target[rows, origins + dest], want_target)
    assert torch.equal(draft[:, (start + dest) % 4096], want_draft)


def check_sampling(tree):
    noise = torch.ones(32, 202048, device="cuda")
    logits = torch.randn(16, 202048, device="cuda")
    params = {
        "temperature": 1.0,
        "top_k": 64,
        "top_p": 0.95,
        "do_sample": True,
        "frequency_penalty": 0.2,
        "presence_penalty": 0.5,
    }
    sampler = Sampler(params, noise)
    sampler.prepare()
    sampler.advance([0] * 15)
    sampler.prepare()
    draws = sampler.draw(logits, tree.depths, tree.ids, tree.paths)
    for i, d in enumerate(tree.depths.tolist()):
        one = Sampler(params, noise)
        one.advance([0] * 15 + tree.ids[tree.paths[i, 1 : d + 1]].tolist())
        token = one.draw(logits[i : i + 1], tree.depths)
        assert token.item() == draws[i].item()


@torch.inference_mode()
def main():
    torch.manual_seed(9238)
    tree = Tree()
    for _ in range(16):
        check_tree(tree)
    print("Tree ranking matches best-first search")
    check_sampling(tree)
    check_commit(tree)
    print("Sampling and in-place KV gather passed")
    check_attention(tree)
    print("Tree attention matches independent prefixes")


if __name__ == "__main__":
    main()
