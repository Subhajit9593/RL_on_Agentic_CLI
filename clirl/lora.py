"""LoRA from scratch: W x + (alpha / r) * B A x, with A random and B = 0.
The reference policy is the same network with the adapters switched off."""
import math
from contextlib import contextmanager

import torch
import torch.nn as nn


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int = 8, alpha: float = 16.0):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.r, self.alpha, self.scale = r, alpha, alpha / r
        self.A = nn.Parameter(torch.empty(r, base.in_features, device=base.weight.device))
        self.B = nn.Parameter(torch.zeros(base.out_features, r, device=base.weight.device))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        self.enabled = True

    def forward(self, x):
        y = self.base(x)
        if self.enabled:
            y = y + self.scale * ((x @ self.A.t()) @ self.B.t())
        return y


def inject_lora(model: nn.Module, r: int = 8, alpha: float = 16.0, targets=("wq", "wv")) -> list:
    """Freeze every base weight and wrap W_q, W_v of every layer. Returns the adapter parameters."""
    for p in model.parameters():
        p.requires_grad_(False)
    params = []
    for blk in model.blocks:
        for name in targets:
            lin = LoRALinear(getattr(blk.attn, name), r, alpha)
            setattr(blk.attn, name, lin)
            params += [lin.A, lin.B]
    return params


def lora_modules(model):
    return [m for m in model.modules() if isinstance(m, LoRALinear)]


def set_adapters(model, enabled: bool):
    for m in lora_modules(model):
        m.enabled = enabled


@contextmanager
def adapters_off(model):
    """pi_ref: identical network, adapters disabled. No second copy of the weights."""
    mods = lora_modules(model)
    old = [m.enabled for m in mods]
    for m in mods:
        m.enabled = False
    try:
        yield model
    finally:
        for m, e in zip(mods, old):
            m.enabled = e


def lora_state(model) -> dict:
    return {k: v.detach().cpu() for k, v in model.state_dict().items() if k.endswith(".A") or k.endswith(".B")}


def load_lora_state(model, state: dict):
    missing = model.load_state_dict(state, strict=False)
    assert not missing.unexpected_keys, missing.unexpected_keys
