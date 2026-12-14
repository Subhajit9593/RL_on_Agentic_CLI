"""Diagnostics behind two findings: DPO likelihood displacement at a high learning
rate, and what the RM-trained GRPO policy exploits (reward hacking)."""
from collections import Counter

import torch

from .common import CKPT_DIR, DATA_DIR, read_jsonl, update_results
from .dpo import CFG as DPO_CFG
from .dpo import seq_logps, train_one
from .lora import adapters_off
from .policy import load_policy
from .reward_model import load_rm
from .rollout import generate, score, sft_completion


@torch.no_grad()
def _pair_stats(model, pairs, device, bs=512):
    pw, pl, rw, rl = [], [], [], []
    for s in range(0, len(pairs), bs):
        a, b = seq_logps(model, pairs[s:s + bs], device)
        with adapters_off(model):
            c, d = seq_logps(model, pairs[s:s + bs], device)
        pw.append(a); pl.append(b); rw.append(c); rl.append(d)
    f = lambda x: float(torch.cat(x).mean())
    return {"log_pi_yw": f(pw), "log_ref_yw": f(rw), "log_pi_yl": f(pl), "log_ref_yl": f(rl)}


def _greedy_stats(model, items, n_examples=5):
    P = [it["prompt"] for it in items]
    ro = generate(model, P, greedy=True)
    r = score(P, ro.texts)
    bad = [(it["gold"], y) for it, y, x in zip(items, ro.texts, r) if x != 1][:n_examples]
    return {"exact_match": sum(x == 1 for x in r) / len(r), "ended_with_eos": sum(ro.ended) / len(r),
            "mean_len": sum(len(t) for t in ro.texts) / len(r), "failures": [{"gold": g, "output": y} for g, y in bad]}


def dpo_displacement(device, verbose=True):
    """DPO (beta = 0.05) from the epoch-2 SFT checkpoint at lr 2e-4 vs the val-selected lr 2e-5."""
    name = "dpo_beta0.05_early_lr2e-4"
    if not (CKPT_DIR / f"{name}.pt").exists():
        train_one(0.05, device, base="sft_early", cfg=dict(DPO_CFG, lr=2e-4), verbose=False, name_suffix="_lr2e-4")
    val, pairs = read_jsonl(DATA_DIR / "val.jsonl"), read_jsonl(DATA_DIR / "pairs_val.jsonl")
    out = {}
    for label, ck in (("lr=2e-4", name), ("lr=2e-5 (selected)", "dpo_beta0.05_early")):
        m = load_policy(device, ck)
        out[label] = {**_pair_stats(m, pairs, device), **_greedy_stats(m, val)}
        if verbose:
            print(f"DPO beta=0.05 {label}: " + ", ".join(f"{k} {v:.3f}" for k, v in out[label].items()
                                                        if isinstance(v, float)))
    return out


def _error_kind(gold: str, out: str):
    g, o = gold.split(), out.split()
    kinds = []
    if not o or o[0] != g[0]:
        kinds.append("command name")
    gn = [t for t in g if t.isdigit()]
    on = [t for t in o if t.isdigit()]
    if gn != on:
        kinds.append("line count")
    gp = [t for t in g if "/" in t]
    op = [t for t in o if "/" in t]
    if gp != op:
        kinds.append("path")
    return kinds or ["other"]


@torch.no_grad()
def reward_hacking(device, verbose=True):
    val = read_jsonl(DATA_DIR / "val.jsonl")
    train = read_jsonl(DATA_DIR / "train.jsonl")
    rm = load_rm(device)
    P = [it["prompt"] for it in val]
    gold_val = rm.score(P, [sft_completion(it["gold"]) for it in val], device).cpu()
    gold_train = rm.score([it["prompt"] for it in train], [sft_completion(it["gold"]) for it in train], device).cpu()
    out = {"rm_on_gold": {"val_mean": float(gold_val.mean()), "train_mean": float(gold_train.mean()),
                          "train_frac_negative": float((gold_train < 0).float().mean())}}
    for name in ("grpo_early", "grpo_rm_early"):
        m = load_policy(device, name)
        ro = generate(m, P, greedy=True)
        r = score(P, ro.texts)
        s = rm.score(P, ro.tokens, device).cpu()
        ok = torch.tensor([x == 1 for x in r])
        wrong = [(it, y, float(sc)) for it, y, x, sc in zip(val, ro.texts, r, s) if x != 1]
        kinds = Counter(k for it, y, _ in wrong for k in _error_kind(it["gold"], y))
        top = sorted(wrong, key=lambda w: -w[2])[:6]
        out[name] = {"exact_match": float(ok.float().mean()), "rm_mean_correct": float(s[ok].mean()),
                     "rm_mean_wrong": float(s[~ok].mean()) if (~ok).any() else None, "n_wrong": len(wrong),
                     "error_kinds": dict(kinds.most_common()),
                     "highest_rm_wrong_outputs": [{"gold": it["gold"], "output": y, "rm": sc} for it, y, sc in top]}
        if verbose:
            print(f"{name}: EM {out[name]['exact_match']:.3f}, RM correct {out[name]['rm_mean_correct']:.2f}, "
                  f"RM wrong {out[name]['rm_mean_wrong']}, error kinds {out[name]['error_kinds']}")
    return out


def run(device, verbose=True):
    res = {"dpo_likelihood_displacement": dpo_displacement(device, verbose),
           "reward_hacking": reward_hacking(device, verbose)}
    update_results("diagnostics", res)
    return res


if __name__ == "__main__":
    from .common import setup
    run(setup())
