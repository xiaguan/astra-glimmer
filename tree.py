"""Speculative prefix tree and in-place commit of the verified KV path."""

import ctypes as C

import torch

from linear import lib, ptrs

lib.build_tree.argtypes = [C.c_void_p] * 8
lib.commit_path.argtypes = [C.c_void_p] * 3 + [C.c_int] * 4
lib.build_tree.restype = lib.commit_path.restype = None


class Tree:
    def __init__(self):
        self.nodes = torch.zeros((2, 16), device="cuda", dtype=torch.long)
        self.ids, self.parents = self.nodes.unbind()
        self.depths = torch.arange(16, device="cuda")
        self.paths = torch.where(
            self.depths[:, None] >= self.depths, self.depths, -1
        ).int()
        self.parents.copy_(self.depths - 1)

    def reset(self):
        # Standalone graph replays and prompt lookup use a linear path.
        self.depths.copy_(torch.arange(16, device="cuda"))
        self.paths.copy_(
            torch.where(self.depths[:, None] >= self.depths, self.depths, -1)
        )
        self.parents.copy_(self.depths - 1)

    def bind_cache(self, layers, draft):
        banks = [cache.data_ptr() for layer in layers for cache in (layer.k, layer.v)]
        # Split each 8-head draft cache into four banks of 2 heads.
        for layer in draft.kv:
            for kv in layer:
                banks.extend(part.data_ptr() for part in kv.chunk(4, dim=1))
        self.banks = torch.tensor(banks, device="cuda")

    def rank(self, edges, candidates, token):
        lib.build_tree(
            *ptrs(
                edges,
                candidates,
                token,
                self.ids,
                self.parents,
                self.paths,
                self.depths,
            )
        )

    def follow(self, sampled, start, base, budget, eos):
        # A single transfer supplies the target choices and tree topology.
        width = len(sampled)
        ids, parents, choices = torch.cat(
            (self.nodes[:, :width], sampled[None])
        ).tolist()
        children = {(parents[i], ids[i]): i for i in range(1, width)}
        node = 0
        tokens = []
        while True:
            token = choices[node]
            tokens.append(token)
            if token in eos or len(tokens) == budget:
                break
            child = children.get((node, token))
            if child is None:
                break
            node = child
        # Node order is topological. Skip the copy for an unbranched path.
        if node + 1 != len(tokens):
            lib.commit_path(
                *ptrs(self.banks, self.paths[node]),
                start,
                base,
                len(tokens),
                len(self.banks),
            )
        return tokens
