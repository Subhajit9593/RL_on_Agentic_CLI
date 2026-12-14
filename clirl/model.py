"""Decoder-only byte Transformer: pre-norm RMSNorm, multi-head causal
self-attention with RoPE on Q/K, SwiGLU MLP, KV cache for decoding."""
import math
from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from .common import CTX, VOCAB


@dataclass
class Config:
    vocab: int = VOCAB
    d_model: int = 256
    n_layers: int = 4
    n_heads: int = 4
    d_ff: int = 688          # ~ 8/3 * d_model, multiple of 16
    ctx: int = CTX
    rope_base: float = 10000.0
    max_pos: int = 256       # RoPE table size (>= ctx)


# Attention backend: "explicit" (matmul + softmax, written out) or "sdpa".
# The explicit path is the reference; sdpa is only compared against it.
ATTN_BACKEND = "explicit"


class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d))

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


def rope_tables(d_head: int, max_pos: int, base: float):
    """cos/sin of angle m * theta_i, theta_i = base^(-2i/d_head), shape [max_pos, d_head/2]."""
    inv = base ** (-torch.arange(0, d_head, 2, dtype=torch.float64) / d_head)
    ang = torch.arange(max_pos, dtype=torch.float64)[:, None] * inv[None, :]
    return torch.cos(ang).float(), torch.sin(ang).float()


def apply_rope(x, cos, sin):
    """Rotate consecutive pairs (x_{2i}, x_{2i+1}) by the position angle, i.e. the
    complex product (x_{2i} + i x_{2i+1}) * exp(i m theta_i).
    x: [B, H, T, dh]; cos, sin: [B, 1, T, dh/2]."""
    x1, x2 = x[..., 0::2], x[..., 1::2]
    return torch.stack((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1).flatten(-2)


def explicit_attention(q, k, v, mask=None):
    """softmax(Q K^T / sqrt(dh) + mask) V. mask: bool [B|1, 1, Tq, Tk], True = attend;
    None means plain causal with Tq == Tk."""
    Tq, Tk = q.shape[-2], k.shape[-2]
    att = (q @ k.transpose(-2, -1)) / math.sqrt(q.shape[-1])
    if mask is None:
        mask = torch.ones(Tq, Tk, dtype=torch.bool, device=q.device).tril()
    att = att.masked_fill(~mask, float("-inf"))
    return torch.softmax(att, dim=-1) @ v


def sdpa_attention(q, k, v, mask=None):
    if mask is None:
        return F.scaled_dot_product_attention(q, k, v, is_causal=True)
    return F.scaled_dot_product_attention(q, k, v, attn_mask=mask)


def attention(q, k, v, mask=None):
    return sdpa_attention(q, k, v, mask) if ATTN_BACKEND == "sdpa" else explicit_attention(q, k, v, mask)


class KVCache:
    """Pre-allocated per-layer key/value buffers. Keys are stored after RoPE,
    so each cached key already carries its own absolute position."""

    def __init__(self, n_layers, batch, n_heads, max_len, d_head, device, dtype=torch.float32):
        shape = (batch, n_heads, max_len, d_head)
        self.k = [torch.zeros(shape, device=device, dtype=dtype) for _ in range(n_layers)]
        self.v = [torch.zeros(shape, device=device, dtype=dtype) for _ in range(n_layers)]
        self.length = 0

    def update(self, layer, k, v):
        T = k.shape[-2]
        self.k[layer][:, :, self.length:self.length + T] = k
        self.v[layer][:, :, self.length:self.length + T] = v
        end = self.length + T
        return self.k[layer][:, :, :end], self.v[layer][:, :, :end]


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.h, self.dh = cfg.n_heads, cfg.d_model // cfg.n_heads
        self.wq = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.wk = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.wv = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.wo = nn.Linear(cfg.d_model, cfg.d_model, bias=False)

    def qkv(self, x, cos, sin):
        B, T, _ = x.shape
        q = self.wq(x).view(B, T, self.h, self.dh).transpose(1, 2)
        k = self.wk(x).view(B, T, self.h, self.dh).transpose(1, 2)
        v = self.wv(x).view(B, T, self.h, self.dh).transpose(1, 2)
        return apply_rope(q, cos, sin), apply_rope(k, cos, sin), v

    def forward(self, x, cos, sin, mask=None, cache=None, layer=0):
        B, T, D = x.shape
        q, k, v = self.qkv(x, cos, sin)
        if cache is not None:
            k, v = cache.update(layer, k, v)
        y = attention(q, k, v, mask)
        return self.wo(y.transpose(1, 2).reshape(B, T, D))


class SwiGLU(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.w1 = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.w3 = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.w2 = nn.Linear(cfg.d_ff, cfg.d_model, bias=False)

    def forward(self, x):
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class Block(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.norm1, self.attn = RMSNorm(cfg.d_model), CausalSelfAttention(cfg)
        self.norm2, self.mlp = RMSNorm(cfg.d_model), SwiGLU(cfg)

    def forward(self, x, cos, sin, mask=None, cache=None, layer=0):
        x = x + self.attn(self.norm1(x), cos, sin, mask, cache, layer)
        return x + self.mlp(self.norm2(x))


class ByteTransformer(nn.Module):
    def __init__(self, cfg: Config = Config()):
        super().__init__()
        self.cfg = cfg
        self.emb = nn.Embedding(cfg.vocab, cfg.d_model)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.n_layers))
        self.norm_f = RMSNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab, bias=False)
        cos, sin = rope_tables(cfg.d_model // cfg.n_heads, cfg.max_pos, cfg.rope_base)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        self._init()

    def _init(self):
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Embedding)):
                nn.init.normal_(m.weight, std=0.02)
        for b in self.blocks:   # scaled residual projections
            nn.init.normal_(b.attn.wo.weight, std=0.02 / math.sqrt(2 * self.cfg.n_layers))
            nn.init.normal_(b.mlp.w2.weight, std=0.02 / math.sqrt(2 * self.cfg.n_layers))
        nn.init.zeros_(self.lm_head.weight)   # uniform next-byte distribution at step 0

    def new_cache(self, batch, max_len, device):
        c = self.cfg
        return KVCache(c.n_layers, batch, c.n_heads, max_len, c.d_model // c.n_heads, device)

    def forward(self, idx, pos=None, key_mask=None, cache=None, return_hidden=False):
        """idx [B, T] bytes. pos [B, T] RoPE positions (default: slot index).
        key_mask [B, Tk] bool marks real (non-pad) slots, needed only with left padding.
        cache: KVCache for incremental decoding (keys appended at slots cache.length...)."""
        B, T = idx.shape
        start = cache.length if cache is not None else 0
        if pos is None:
            pos = torch.arange(start, start + T, device=idx.device).expand(B, T)
        cos = self.rope_cos[pos][:, None]
        sin = self.rope_sin[pos][:, None]
        mask = None
        if cache is not None or key_mask is not None:
            Tk = start + T
            q_slot = torch.arange(start, Tk, device=idx.device)
            k_slot = torch.arange(Tk, device=idx.device)
            m = (k_slot[None, :] <= q_slot[:, None])[None]           # [1, T, Tk] causal
            if key_mask is not None:
                m = m & key_mask[:, None, :Tk]
            m = m | (k_slot[None, :] == q_slot[:, None])[None]       # a pad query sees itself: no NaN
            mask = m[:, None]                                         # [B|1, 1, T, Tk]
        x = self.emb(idx)
        for i, blk in enumerate(self.blocks):
            x = blk(x, cos, sin, mask, cache, i)
        if cache is not None:
            cache.length += T
        h = self.norm_f(x)
        out = self.lm_head(h)
        return (out, h) if return_hidden else out


def count_params(model: nn.Module, trainable_only=False) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad or not trainable_only)


def save_model(model, path, **extra):
    torch.save({"cfg": asdict(model.cfg), "state": model.state_dict(), **extra}, path)


def load_model(path, device) -> ByteTransformer:
    ck = torch.load(path, map_location=device, weights_only=False)
    m = ByteTransformer(Config(**ck["cfg"])).to(device)
    m.load_state_dict(ck["state"])
    return m


# ---------------------------------------------------------------- checks
@torch.no_grad()
def check_attention_vs_sdpa(device, seed=2026) -> dict:
    """Explicit attention vs F.scaled_dot_product_attention, same weights, causal mask."""
    from .common import generator
    g = generator("cpu", seed)
    model = ByteTransformer().to(device).eval()
    torch.manual_seed(seed)
    nn.init.normal_(model.lm_head.weight, std=0.02)   # non-zero head so the logits comparison is informative
    idx = torch.randint(0, 128, (8, 128), generator=g).to(device)
    x = model.blocks[0].norm1(model.emb(idx))
    pos = torch.arange(128, device=device).expand(8, 128)
    cos, sin = model.rope_cos[pos][:, None], model.rope_sin[pos][:, None]
    q, k, v = model.blocks[0].attn.qkv(x, cos, sin)
    a = explicit_attention(q, k, v)
    b = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    global ATTN_BACKEND
    old = ATTN_BACKEND
    ATTN_BACKEND = "explicit"
    la = model(idx)
    ATTN_BACKEND = "sdpa"
    lb = model(idx)
    ATTN_BACKEND = old
    return {"attention_output_max_abs_diff": float((a - b).abs().max()),
            "full_model_logits_max_abs_diff": float((la - lb).abs().max())}


@torch.no_grad()
def rope_relative_check(d_head=64, seed=2026) -> float:
    """max over m - n = 5 of |<R(q,m),R(k,n)> - <R(q,5),R(k,0)>| (float32)."""
    from .common import generator
    g = generator("cpu", seed)
    q, k = torch.randn(d_head, generator=g), torch.randn(d_head, generator=g)
    cos, sin = rope_tables(d_head, 256, 10000.0)

    def rot(x, m):
        return apply_rope(x.view(1, 1, 1, -1), cos[m].view(1, 1, 1, -1), sin[m].view(1, 1, 1, -1)).flatten()
    ref = torch.dot(rot(q, 5), rot(k, 0))
    return max(float((torch.dot(rot(q, m), rot(k, m - 5)) - ref).abs()) for m in range(5, 256))
