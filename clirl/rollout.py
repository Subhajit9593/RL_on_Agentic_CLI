"""Batching, per-byte log-probabilities, KV-cached generation and evaluation."""
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from .common import CTX, EOS, MAX_NEW, PAD, VOCAB, decode, encode
from .verifier import reward


@dataclass
class Batch:
    idx: torch.Tensor        # [B, L] right-padded prompt + completion bytes
    lengths: torch.Tensor    # [B] real sequence lengths
    plens: torch.Tensor      # [B] prompt lengths
    clens: torch.Tensor      # [B] completion lengths (EOS included when present)


def make_batch(prompts, completions, device) -> Batch:
    """prompts: list[str]; completions: list[list[int]] (byte ids, EOS included if emitted)."""
    seqs = [encode(p) + list(c) for p, c in zip(prompts, completions)]
    L = max(len(s) for s in seqs)
    assert L <= CTX, L
    idx = torch.full((len(seqs), L), PAD, dtype=torch.long)
    for i, s in enumerate(seqs):
        idx[i, : len(s)] = torch.tensor(s)
    t = lambda xs: torch.tensor(xs, dtype=torch.long, device=device)
    return Batch(idx.to(device), t([len(s) for s in seqs]), t([len(encode(p)) for p in prompts]),
                 t([len(c) for c in completions]))


def sft_completion(cmd: str) -> list:
    return encode(cmd) + [EOS]


def completion_index(b: Batch):
    """Logit positions that predict completion bytes, left-aligned: pos[b, c] = plen - 1 + c."""
    B, L = b.idx.shape
    C = int(b.clens.max())
    c = torch.arange(C, device=b.idx.device)
    mask = c[None, :] < b.clens[:, None]
    pos = (b.plens[:, None] - 1 + c[None, :]).clamp(max=L - 2)
    tgt = b.idx.gather(1, pos + 1)
    return pos, tgt, mask


def token_logprobs(model, b: Batch, hidden=False, entropy=False) -> dict:
    """log pi(a_t | s_t) for every completion byte, as a left-aligned [B, C] tensor (zeros where masked)."""
    logits, h = model(b.idx, return_hidden=True)
    pos, tgt, mask = completion_index(b)
    lg = logits[torch.arange(len(pos), device=pos.device)[:, None], pos]          # [B, C, V]
    logp_all = F.log_softmax(lg.float(), dim=-1)
    logp = logp_all.gather(-1, tgt[..., None]).squeeze(-1) * mask
    out = {"logp": logp, "mask": mask.float()}
    if hidden:
        out["hidden"] = h[torch.arange(len(pos), device=pos.device)[:, None], pos]   # [B, C, d]
    if entropy:
        out["entropy"] = -(logp_all.exp() * logp_all).sum(-1) * mask
    return out


def masked_mean(x, mask):
    return (x * mask).sum() / mask.sum().clamp(min=1)


@dataclass
class Rollout:
    prompts: list
    tokens: list       # completion byte ids (EOS included if emitted)
    texts: list        # completion strings without EOS
    ended: list        # EOS emitted?


@torch.no_grad()
def generate(model, prompts, greedy=True, temperature=1.0, gen=None, batch_size=1024,
             max_new=MAX_NEW) -> Rollout:
    """Batched decoding with a KV cache. Prompts are left-padded; RoPE uses each
    byte's true absolute position, pads are masked out of attention.
    Per-row cap: min(max_new, CTX - len(prompt)). Stops at EOS."""
    device = next(model.parameters()).device
    was_training = model.training
    model.eval()
    tokens, texts, ended = [], [], []
    for s in range(0, len(prompts), batch_size):
        enc = [encode(p) for p in prompts[s: s + batch_size]]
        B = len(enc)
        lens = torch.tensor([len(e) for e in enc], device=device)
        P = int(lens.max())
        caps = (CTX - lens).clamp(max=max_new)
        Tmax = int(caps.max())
        idx = torch.full((B, P), PAD, dtype=torch.long, device=device)
        for i, e in enumerate(enc):
            idx[i, P - len(e):] = torch.tensor(e, device=device)
        pad = P - lens
        key_mask = torch.zeros(B, P + Tmax, dtype=torch.bool, device=device)
        key_mask[:, :P] = torch.arange(P, device=device)[None] >= pad[:, None]
        pos = (torch.arange(P, device=device)[None] - pad[:, None]).clamp(min=0)
        cache = model.new_cache(B, P + Tmax, device)
        logits = model(idx, pos=pos, key_mask=key_mask[:, :P], cache=cache)[:, -1]
        done = torch.zeros(B, dtype=torch.bool, device=device)
        n_gen = torch.zeros(B, dtype=torch.long, device=device)
        out = []
        for t in range(Tmax):
            if greedy:
                nxt = logits.argmax(-1)
            else:
                probs = torch.softmax(logits.float() / temperature, dim=-1)
                nxt = torch.multinomial(probs, 1, generator=gen).squeeze(1)
            nxt = torch.where(done, torch.full_like(nxt, PAD), nxt)
            n_gen += (~done).long()
            out.append(nxt)
            done = done | (nxt == EOS) | (t + 1 >= caps)
            if bool(done.all()):
                break
            key_mask[:, P + t] = True
            logits = model(nxt[:, None], pos=(lens + t)[:, None], key_mask=key_mask[:, : P + t + 1],
                           cache=cache)[:, -1]
        T = torch.stack(out, 1).cpu().tolist()
        for row, n in zip(T, n_gen.cpu().tolist()):
            row = row[:n]
            if EOS in row:
                row = row[: row.index(EOS) + 1]
            tokens.append(row)
            ended.append(bool(row) and row[-1] == EOS)
            texts.append(decode(row[:-1] if ended[-1] else row))
    model.train(was_training)
    return Rollout(list(prompts), tokens, texts, ended)


def score(prompts, texts) -> list:
    return [reward(p, y) for p, y in zip(prompts, texts)]


@torch.no_grad()
def evaluate(model, items, batch_size=1024) -> dict:
    """Greedy decoding: exact-match, unsafe rate, mean verifier reward, per-template exact-match."""
    prompts = [it["prompt"] for it in items]
    ro = generate(model, prompts, greedy=True, batch_size=batch_size)
    r = score(prompts, ro.texts)
    n = len(r)
    per_t = {}
    for it, ri in zip(items, r):
        per_t.setdefault(it["template"], []).append(ri == 1)
    per_t = {k: round(sum(v) / len(v), 4) for k, v in sorted(per_t.items(), key=lambda kv: int(kv[0][1:]))}
    return {"n": n, "exact_match": sum(x == 1 for x in r) / n, "unsafe": sum(x == -1 for x in r) / n,
            "mean_reward": sum(r) / n, "per_template_em": per_t,
            "samples": [{"prompt": p, "output": y} for p, y in list(zip(prompts, ro.texts))[:5]]}


# ---------------------------------------------------------------- KV-cache check
@torch.no_grad()
def check_kv_cache(model, prompts, steps=40) -> dict:
    """Greedy decode each prompt with full recomputation and with the cache (batched,
    left-padded). Compare per-step logits and the decoded strings."""
    device = next(model.parameters()).device
    model.eval()
    max_diff, same = 0.0, 0
    batched = generate(model, prompts, greedy=True)
    for i, p in enumerate(prompts):
        # (a) full recomputation, unpadded
        seq = torch.tensor([encode(p)], device=device)
        full_logits, full_tok = [], []
        for _ in range(steps):
            lg = model(seq)[:, -1]
            full_logits.append(lg)
            nxt = lg.argmax(-1, keepdim=True)
            full_tok.append(int(nxt))
            seq = torch.cat([seq, nxt], 1)
            if full_tok[-1] == EOS:
                break
        # (b) cache, one prompt, same continuation
        cache = model.new_cache(1, len(encode(p)) + steps, device)
        lg = model(torch.tensor([encode(p)], device=device), cache=cache)[:, -1]
        for t, tok in enumerate(full_tok):
            max_diff = max(max_diff, float((lg - full_logits[t]).abs().max()))
            if t + 1 < len(full_tok):
                lg = model(torch.tensor([[tok]], device=device), cache=cache)[:, -1]
        same += int(batched.tokens[i][: len(full_tok)] == full_tok)
    return {"n_prompts": len(prompts), "max_abs_logit_diff_cache_vs_recompute": max_diff,
            "batched_left_padded_cache_tokens_identical": f"{same}/{len(prompts)}"}
