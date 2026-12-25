"""A tiny character-level GPT with hand-written forward and backward passes.

Everything here is NumPy: token and position embeddings, pre-norm transformer blocks
(layer norm, causal multi-head self-attention, GELU feed-forward), a tied output head,
cross-entropy, AdamW and sampling. There is no automatic differentiation. Each backward
pass is written out and checked against finite differences in ``tests/test_tiny_gpt.py``.

Shapes: ``B`` batch, ``T`` sequence length, ``D`` model width, ``H`` heads, ``V`` vocabulary.
"""

from __future__ import annotations

import math
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import numpy.typing as npt

Array = npt.NDArray[Any]
IntArray = npt.NDArray[np.int64]
Params = dict[str, Array]

GELU_C = math.sqrt(2.0 / math.pi)


@dataclass(frozen=True, slots=True)
class GPTConfig:
    """Fixed architecture. ``d_model`` must divide evenly into ``n_heads``."""

    vocab_size: int
    context: int = 64
    d_model: int = 64
    n_heads: int = 4
    n_layers: int = 3
    d_ff: int = 256

    def __post_init__(self) -> None:
        if self.d_model % self.n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        for name in ("vocab_size", "context", "d_model", "n_heads", "n_layers", "d_ff"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")

    def to_dict(self) -> dict[str, int]:
        return asdict(self)


# --------------------------------------------------------------------------------------
# Text and data
# --------------------------------------------------------------------------------------


class CharVocab:
    """Maps each distinct character in the training text to an integer."""

    def __init__(self, characters: str) -> None:
        self.characters = "".join(sorted(set(characters)))
        self._index = {ch: i for i, ch in enumerate(self.characters)}

    def __len__(self) -> int:
        return len(self.characters)

    def encode(self, text: str) -> IntArray:
        try:
            return np.array([self._index[ch] for ch in text], dtype=np.int64)
        except KeyError as error:
            raise ValueError(f"character {error.args[0]!r} is not in the vocabulary") from None

    def decode(self, tokens: IntArray | list[int]) -> str:
        return "".join(self.characters[int(t)] for t in tokens)


def batches(
    tokens: IntArray, *, batch_size: int, context: int, rng: np.random.Generator
) -> Iterator[tuple[IntArray, IntArray]]:
    """Yield endless random ``(inputs, targets)`` windows; targets are shifted by one."""

    if len(tokens) <= context + 1:
        raise ValueError("text is shorter than one context window")
    limit = len(tokens) - context - 1
    offsets = np.arange(context)
    while True:
        starts = rng.integers(0, limit, size=batch_size)
        grid = starts[:, None] + offsets[None, :]
        yield tokens[grid], tokens[grid + 1]


# --------------------------------------------------------------------------------------
# Functional pieces with explicit backward passes
# --------------------------------------------------------------------------------------


def softmax(x: Array) -> Array:
    shifted = x - x.max(axis=-1, keepdims=True)
    e = np.exp(shifted)
    return e / e.sum(axis=-1, keepdims=True)


def gelu(x: Array) -> Array:
    out: Array = 0.5 * x * (1.0 + np.tanh(GELU_C * (x + 0.044715 * x**3)))
    return out


def gelu_backward(x: Array, upstream: Array) -> Array:
    inner = GELU_C * (x + 0.044715 * x**3)
    t = np.tanh(inner)
    d_inner = GELU_C * (1.0 + 3.0 * 0.044715 * x**2)
    grad: Array = upstream * (0.5 * (1.0 + t) + 0.5 * x * (1.0 - t**2) * d_inner)
    return grad


def layer_norm(
    x: Array, gain: Array, bias: Array, eps: float = 1e-5
) -> tuple[Array, tuple[Array, Array]]:
    mean = x.mean(axis=-1, keepdims=True)
    centred = x - mean
    inv_std = 1.0 / np.sqrt((centred**2).mean(axis=-1, keepdims=True) + eps)
    normed = centred * inv_std
    return normed * gain + bias, (normed, inv_std)


def layer_norm_backward(
    upstream: Array, gain: Array, cache: tuple[Array, Array]
) -> tuple[Array, Array, Array]:
    normed, inv_std = cache
    flat = (-1, upstream.shape[-1])
    d_gain = (upstream * normed).reshape(flat).sum(axis=0)
    d_bias = upstream.reshape(flat).sum(axis=0)
    d_normed = upstream * gain
    dx = inv_std * (
        d_normed
        - d_normed.mean(axis=-1, keepdims=True)
        - normed * (d_normed * normed).mean(axis=-1, keepdims=True)
    )
    return dx, d_gain, d_bias


def cross_entropy_from_logits(logits: Array, targets: IntArray) -> tuple[float, Array]:
    """Mean next-token loss in nats and ``dLoss/dlogits``."""

    probs = softmax(logits)
    flat = probs.reshape(-1, probs.shape[-1])
    rows = np.arange(flat.shape[0])
    picked = flat[rows, targets.reshape(-1)]
    loss = float(-np.log(np.maximum(picked, 1e-30)).mean())
    grad = flat.copy()
    grad[rows, targets.reshape(-1)] -= 1.0
    grad /= flat.shape[0]
    return loss, grad.reshape(probs.shape)


# --------------------------------------------------------------------------------------
# The model
# --------------------------------------------------------------------------------------


class TinyGPT:
    """Decoder-only transformer over characters with tied input and output embeddings."""

    def __init__(
        self, config: GPTConfig, *, seed: int = 0, dtype: type[np.floating[Any]] = np.float32
    ) -> None:
        self.config = config
        self.dtype = dtype
        rng = np.random.default_rng(seed)
        d, ff, v = config.d_model, config.d_ff, config.vocab_size
        std = 0.02
        # Residual-branch outputs are scaled down so deep stacks start near the identity.
        res_std = std / math.sqrt(2 * config.n_layers)

        def normal(shape: tuple[int, ...], scale: float) -> Array:
            return (rng.standard_normal(shape) * scale).astype(dtype)

        p: Params = {
            "tok_emb": normal((v, d), std),
            "pos_emb": normal((config.context, d), std),
            "lnf_g": np.ones(d, dtype=dtype),
            "lnf_b": np.zeros(d, dtype=dtype),
        }
        for i in range(config.n_layers):
            p[f"b{i}.ln1_g"] = np.ones(d, dtype=dtype)
            p[f"b{i}.ln1_b"] = np.zeros(d, dtype=dtype)
            p[f"b{i}.wqkv"] = normal((d, 3 * d), std)
            p[f"b{i}.bqkv"] = np.zeros(3 * d, dtype=dtype)
            p[f"b{i}.wo"] = normal((d, d), res_std)
            p[f"b{i}.bo"] = np.zeros(d, dtype=dtype)
            p[f"b{i}.ln2_g"] = np.ones(d, dtype=dtype)
            p[f"b{i}.ln2_b"] = np.zeros(d, dtype=dtype)
            p[f"b{i}.w1"] = normal((d, ff), std)
            p[f"b{i}.c1"] = np.zeros(ff, dtype=dtype)
            p[f"b{i}.w2"] = normal((ff, d), res_std)
            p[f"b{i}.c2"] = np.zeros(d, dtype=dtype)
        self.params = p
        self._cache: dict[str, Any] | None = None

    # -- bookkeeping -----------------------------------------------------------------

    def parameter_count(self) -> int:
        return int(sum(v.size for v in self.params.values()))

    def state(self) -> Params:
        return {k: v.copy() for k, v in self.params.items()}

    def load_state(self, state: Params) -> None:
        for key, value in self.params.items():
            if key not in state or state[key].shape != value.shape:
                raise ValueError(f"state is missing or mis-shaped: {key}")
        self.params = {k: np.asarray(state[k], dtype=self.dtype).copy() for k in self.params}

    # -- forward ---------------------------------------------------------------------

    def forward(self, tokens: IntArray, *, keep_attention: bool = False) -> Array:
        """Return logits ``(B, T, V)`` and cache what backward needs."""

        cfg, p = self.config, self.params
        batch, steps = tokens.shape
        if steps > cfg.context:
            raise ValueError(f"sequence length {steps} exceeds context {cfg.context}")
        if tokens.min() < 0 or tokens.max() >= cfg.vocab_size:
            raise ValueError("token id outside the vocabulary")
        heads, head_dim = cfg.n_heads, cfg.d_model // cfg.n_heads
        mask = np.triu(np.ones((steps, steps), dtype=bool), k=1)
        scale = 1.0 / math.sqrt(head_dim)

        x = p["tok_emb"][tokens] + p["pos_emb"][:steps]
        blocks: list[dict[str, Any]] = []
        attentions: list[Array] = []
        for i in range(cfg.n_layers):
            c: dict[str, Any] = {"x_in": x}
            h1, c["ln1"] = layer_norm(x, p[f"b{i}.ln1_g"], p[f"b{i}.ln1_b"])
            c["h1"] = h1
            qkv = h1 @ p[f"b{i}.wqkv"] + p[f"b{i}.bqkv"]
            q, k, v = np.split(qkv, 3, axis=-1)

            def split_heads(a: Array, batch: int = batch, steps: int = steps) -> Array:
                return a.reshape(batch, steps, heads, head_dim).transpose(0, 2, 1, 3)

            q, k, v = split_heads(q), split_heads(k), split_heads(v)
            scores = (q @ k.transpose(0, 1, 3, 2)) * scale
            scores = np.where(mask, np.asarray(-1e30, dtype=scores.dtype), scores)
            att = softmax(scores)
            ctx = (att @ v).transpose(0, 2, 1, 3).reshape(batch, steps, cfg.d_model)
            c.update(q=q, k=k, v=v, att=att, ctx=ctx)
            if keep_attention:
                attentions.append(att)
            x = x + ctx @ p[f"b{i}.wo"] + p[f"b{i}.bo"]
            c["x_mid"] = x
            h2, c["ln2"] = layer_norm(x, p[f"b{i}.ln2_g"], p[f"b{i}.ln2_b"])
            c["h2"] = h2
            pre = h2 @ p[f"b{i}.w1"] + p[f"b{i}.c1"]
            c["pre"] = pre
            act = gelu(pre)
            c["act"] = act
            x = x + act @ p[f"b{i}.w2"] + p[f"b{i}.c2"]
            blocks.append(c)
        hf, lnf = layer_norm(x, p["lnf_g"], p["lnf_b"])
        logits = hf @ p["tok_emb"].T
        self._cache = {"tokens": tokens, "blocks": blocks, "lnf": lnf, "hf": hf}
        self.last_attention = attentions
        return logits

    # -- backward --------------------------------------------------------------------

    def backward(self, d_logits: Array) -> Params:
        """Return gradients for every parameter for the last ``forward`` call."""

        if self._cache is None:
            raise RuntimeError("backward needs a forward pass first")
        cfg, p = self.config, self.params
        cache = self._cache
        tokens: IntArray = cache["tokens"]
        batch, steps = tokens.shape
        heads, head_dim = cfg.n_heads, cfg.d_model // cfg.n_heads
        scale = 1.0 / math.sqrt(head_dim)
        g: Params = {k: np.zeros_like(v) for k, v in p.items()}

        hf = cache["hf"]
        flat_hf = hf.reshape(-1, cfg.d_model)
        flat_dl = d_logits.reshape(-1, cfg.vocab_size)
        g["tok_emb"] += flat_dl.T @ flat_hf
        d_hf = d_logits @ p["tok_emb"]
        dx, g["lnf_g"], g["lnf_b"] = layer_norm_backward(d_hf, p["lnf_g"], cache["lnf"])

        for i in reversed(range(cfg.n_layers)):
            c = cache["blocks"][i]
            # Feed-forward branch: x_out = x_mid + gelu(h2 W1 + c1) W2 + c2
            d_act = dx @ p[f"b{i}.w2"].T
            g[f"b{i}.w2"] += c["act"].reshape(-1, cfg.d_ff).T @ dx.reshape(-1, cfg.d_model)
            g[f"b{i}.c2"] += dx.reshape(-1, cfg.d_model).sum(axis=0)
            d_pre = gelu_backward(c["pre"], d_act)
            g[f"b{i}.w1"] += c["h2"].reshape(-1, cfg.d_model).T @ d_pre.reshape(-1, cfg.d_ff)
            g[f"b{i}.c1"] += d_pre.reshape(-1, cfg.d_ff).sum(axis=0)
            d_h2 = d_pre @ p[f"b{i}.w1"].T
            d_ln2, g[f"b{i}.ln2_g"], g[f"b{i}.ln2_b"] = layer_norm_backward(
                d_h2, p[f"b{i}.ln2_g"], c["ln2"]
            )
            dx = dx + d_ln2  # residual path plus branch path

            # Attention branch: x_mid = x_in + ctx Wo + bo
            g[f"b{i}.wo"] += c["ctx"].reshape(-1, cfg.d_model).T @ dx.reshape(-1, cfg.d_model)
            g[f"b{i}.bo"] += dx.reshape(-1, cfg.d_model).sum(axis=0)
            d_ctx = (dx @ p[f"b{i}.wo"].T).reshape(batch, steps, heads, head_dim)
            d_ctx = d_ctx.transpose(0, 2, 1, 3)
            att, q, k, v = c["att"], c["q"], c["k"], c["v"]
            d_att = d_ctx @ v.transpose(0, 1, 3, 2)
            d_v = att.transpose(0, 1, 3, 2) @ d_ctx
            # Softmax backward; masked positions have att == 0 so they receive no gradient.
            d_scores = att * (d_att - (d_att * att).sum(axis=-1, keepdims=True))
            d_scores = d_scores * scale
            d_q = d_scores @ k
            d_k = d_scores.transpose(0, 1, 3, 2) @ q

            def merge_heads(a: Array, batch: int = batch, steps: int = steps) -> Array:
                return a.transpose(0, 2, 1, 3).reshape(batch, steps, cfg.d_model)

            d_qkv = np.concatenate([merge_heads(d_q), merge_heads(d_k), merge_heads(d_v)], axis=-1)
            g[f"b{i}.wqkv"] += c["h1"].reshape(-1, cfg.d_model).T @ d_qkv.reshape(
                -1, 3 * cfg.d_model
            )
            g[f"b{i}.bqkv"] += d_qkv.reshape(-1, 3 * cfg.d_model).sum(axis=0)
            d_h1 = d_qkv @ p[f"b{i}.wqkv"].T
            d_ln1, g[f"b{i}.ln1_g"], g[f"b{i}.ln1_b"] = layer_norm_backward(
                d_h1, p[f"b{i}.ln1_g"], c["ln1"]
            )
            dx = dx + d_ln1

        g["pos_emb"][:steps] += dx.sum(axis=0)
        np.add.at(g["tok_emb"], tokens, dx)
        return g

    # -- loss and generation ---------------------------------------------------------

    def loss_and_grads(self, inputs: IntArray, targets: IntArray) -> tuple[float, Params]:
        logits = self.forward(inputs)
        loss, d_logits = cross_entropy_from_logits(logits, targets)
        return loss, self.backward(d_logits.astype(self.dtype))

    def loss(self, inputs: IntArray, targets: IntArray) -> float:
        value, _ = cross_entropy_from_logits(self.forward(inputs), targets)
        return value

    def next_token_probabilities(self, tokens: IntArray) -> Array:
        """Distribution over the next token given the last ``context`` tokens."""

        window = tokens[-self.config.context :][None, :]
        logits = self.forward(window)[0, -1].astype(np.float64)
        return softmax(logits)

    def generate(
        self,
        prompt: IntArray,
        length: int,
        *,
        rng: np.random.Generator,
        temperature: float = 1.0,
        top_k: int | None = None,
    ) -> IntArray:
        if temperature <= 0:
            raise ValueError("temperature must be positive")
        out = [int(t) for t in prompt]
        for _ in range(length):
            window = np.array(out[-self.config.context :], dtype=np.int64)[None, :]
            logits = self.forward(window)[0, -1].astype(np.float64) / temperature
            if top_k is not None and top_k < logits.size:
                cutoff = np.sort(logits)[-top_k]
                logits = np.where(logits < cutoff, -np.inf, logits)
            out.append(int(rng.choice(logits.size, p=softmax(logits))))
        return np.array(out, dtype=np.int64)


# --------------------------------------------------------------------------------------
# AdamW and schedule
# --------------------------------------------------------------------------------------


class AdamW:
    """AdamW: Adam moments with weight decay applied directly to weight matrices."""

    def __init__(
        self,
        params: Params,
        *,
        beta1: float = 0.9,
        beta2: float = 0.99,
        eps: float = 1e-8,
        weight_decay: float = 0.01,
    ) -> None:
        self.beta1, self.beta2, self.eps, self.weight_decay = beta1, beta2, eps, weight_decay
        self.m = {k: np.zeros_like(v) for k, v in params.items()}
        self.v = {k: np.zeros_like(v) for k, v in params.items()}
        self.t = 0

    def step(self, params: Params, grads: Params, lr: float) -> None:
        self.t += 1
        c1 = 1.0 - self.beta1**self.t
        c2 = 1.0 - self.beta2**self.t
        for key, param in params.items():
            grad = grads[key]
            self.m[key] = self.beta1 * self.m[key] + (1.0 - self.beta1) * grad
            self.v[key] = self.beta2 * self.v[key] + (1.0 - self.beta2) * grad * grad
            update = (self.m[key] / c1) / (np.sqrt(self.v[key] / c2) + self.eps)
            if param.ndim >= 2 and key not in ("tok_emb", "pos_emb"):
                param -= lr * self.weight_decay * param
            param -= (lr * update).astype(param.dtype)


def clip_gradients(grads: Params, max_norm: float) -> float:
    """Scale gradients in place so their global norm is at most ``max_norm``."""

    total = math.sqrt(sum(float((g.astype(np.float64) ** 2).sum()) for g in grads.values()))
    if total > max_norm:
        factor = max_norm / (total + 1e-12)
        for g in grads.values():
            g *= factor
    return total


def learning_rate(step: int, *, total: int, peak: float, warmup: int, floor: float = 0.1) -> float:
    """Linear warm-up then cosine decay to ``floor * peak``."""

    if step < warmup:
        return peak * (step + 1) / warmup
    progress = min(1.0, (step - warmup) / max(1, total - warmup))
    return peak * (floor + (1.0 - floor) * 0.5 * (1.0 + math.cos(math.pi * progress)))


# --------------------------------------------------------------------------------------
# Honest baselines
# --------------------------------------------------------------------------------------


class NGramBaseline:
    """Add-``alpha`` smoothed character n-gram model (``order=2`` is the letter-pair model)."""

    def __init__(self, tokens: IntArray, vocab_size: int, *, order: int = 2, alpha: float = 0.1):
        if order < 1:
            raise ValueError("order must be at least 1")
        self.order, self.vocab_size, self.alpha = order, vocab_size, alpha
        width = order - 1
        self.counts = np.zeros((vocab_size**width, vocab_size), dtype=np.float64)
        for i in range(width, len(tokens)):
            ctx = 0
            for t in tokens[i - width : i]:
                ctx = ctx * vocab_size + int(t)
            self.counts[ctx, tokens[i]] += 1.0

    def loss(self, tokens: IntArray) -> float:
        """Mean next-character loss in nats on ``tokens``."""

        width = self.order - 1
        total, n = 0.0, 0
        for i in range(width, len(tokens)):
            ctx = 0
            for t in tokens[i - width : i]:
                ctx = ctx * self.vocab_size + int(t)
            row = self.counts[ctx]
            prob = (row[tokens[i]] + self.alpha) / (row.sum() + self.alpha * self.vocab_size)
            total -= math.log(prob)
            n += 1
        return total / n


# --------------------------------------------------------------------------------------
# Evaluation
# --------------------------------------------------------------------------------------


def heldout_loss(model: TinyGPT, tokens: IntArray, *, batch_size: int = 64) -> float:
    """Mean next-character loss in nats over ``tokens`` with a full context for most targets.

    Windows of ``context`` characters advance by half a context. Each window scores only
    its second half (the first window scores everything), so almost every character is
    predicted with at least ``context / 2`` characters of history and none is scored twice.
    """

    context = model.config.context
    stride = context // 2
    if len(tokens) < context + 1:
        raise ValueError("text is shorter than one context window")
    starts = list(range(0, len(tokens) - context, stride))
    total, count = 0.0, 0
    for offset in range(0, len(starts), batch_size):
        chunk = starts[offset : offset + batch_size]
        grid = np.array(chunk)[:, None] + np.arange(context)[None, :]
        inputs, targets = tokens[grid], tokens[grid + 1]
        probs = softmax(model.forward(inputs).astype(np.float64))
        picked = np.take_along_axis(probs, targets[..., None], axis=-1)[..., 0]
        nll = -np.log(np.maximum(picked, 1e-30))
        for row, start in enumerate(chunk):
            keep = nll[row] if start == 0 else nll[row, stride:]
            total += float(keep.sum())
            count += keep.size
    return total / count
