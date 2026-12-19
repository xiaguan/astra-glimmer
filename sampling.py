"""Single-sequence target sampling with position-indexed randomness."""

import torch


class Sampler:
    """Every position has one exponential race over target vocabulary ids.

    In speculative mode the draft can see the same random numbers when
    ranking candidates. It never changes the race: at any position, the
    target selects argmax(p_i / E_i) with E_i independent Exp(1). Taking
    a different path or verifying extra rows consumes no future draws.
    """

    def __init__(self, params, noise, prompt=()):
        self.temperature = params["temperature"]
        self.top_p = params["top_p"]
        self.top_k = params["top_k"]
        self.min_p = params.get("min_p", 0)
        self.required = params.get("required")
        self.repetition = params.get("repetition_penalty", 1)
        self.bias = None
        if bias := params.get("logit_bias"):
            self.bias = torch.zeros_like(noise[0])
            self.bias[list(bias)] = torch.tensor(list(bias.values()), device="cuda")
        if self.repetition != 1:
            self.seen = torch.zeros_like(noise[0], dtype=torch.bool)
            self.seen[list(prompt)] = True
        self.greedy = (
            not params["do_sample"]
            or self.temperature < 1.18e-38  # smallest normal FP32
            or self.top_p == 0
            or self.top_k == 1
        )
        self.noise = noise
        self.freq = params.get("frequency_penalty", 0)
        self.presence = params.get("presence_penalty", 0)
        self.counts = (
            torch.zeros_like(noise[0])
            if self.freq or self.presence or self.repetition != 1
            else None
        )
        self.block = -1
        self.position = 0

    def prepare(self):
        # Keep a full proposal's worth of independent random numbers ahead.
        # Refill only the half that cannot be read by the next verification.
        if not self.greedy:
            while self.block <= self.position // 16:
                self.block += 1
                begin = (self.block % 2) * 16
                self.noise[begin : begin + 16].exponential_()

    def draw(self, rows, depths, inputs=None, paths=None):
        m = len(rows)
        if self.bias is not None:
            rows = rows + self.bias
        if self.counts is not None:
            counts = self.counts
            if m > 1:
                # The root input is already included in the running count.
                col = paths[:m, 1:m]
                counts = counts.expand(m, -1).clone()
                counts.scatter_add_(1, inputs[col], (col >= 0).float())
            if self.repetition != 1:
                penalized = torch.where(
                    rows > 0, rows / self.repetition, rows * self.repetition
                )
                rows = torch.where(self.seen | (counts > 0), penalized, rows)
            rows = rows - counts * self.freq - (counts > 0) * self.presence
        if self.required:
            # Only constrain the recipient when the client explicitly forces a tool.
            assert m == 1
            allowed = sorted({h[0] for h in self.required})
            if len(allowed) == 1:
                return torch.full((1,), allowed[0], dtype=torch.long, device="cuda")
            mask = torch.full_like(rows, -torch.inf)
            mask[0, allowed] = 0
            rows = rows + mask
        if self.greedy:
            return rows.argmax(1)
        k = self.top_k
        vocab = rows.shape[-1]
        if k <= 0 and self.top_p == 1:
            values = rows
            idx = None
        else:
            values, idx = rows.topk(min(vocab, k) if k > 0 else vocab)
        # Center before dividing, including for very low temperatures.
        scaled = (values - values.amax(1, keepdim=True)) / self.temperature
        prob = scaled.softmax(1)
        if self.top_p < 1:
            prob.masked_fill_(prob.cumsum(1) - prob >= self.top_p, 0)
        if self.min_p:
            prob.masked_fill_(prob < prob.amax(1, keepdim=True) * self.min_p, 0)
        slots = (self.position + depths[:m]) % 32
        if idx is None:
            return (prob / self.noise[slots]).argmax(1)
        z = self.noise[slots[:, None], idx]
        return idx.gather(1, (prob / z).argmax(1, keepdim=True)).flatten()

    def advance(self, tokens):
        self.position += len(tokens)
        if self.required:
            suffixes = [h[1:] for h in self.required if h[0] == tokens[0]]
            self.required = None if [] in suffixes else suffixes
        if self.counts is not None:
            ids = torch.tensor(tokens, device="cuda")
            self.counts.index_add_(0, ids, torch.ones_like(ids, dtype=torch.float32))
