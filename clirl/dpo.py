"""Direct Preference Optimization with LoRA; pi_ref = the same network with adapters off."""
import math
import time

import torch
import torch.nn.functional as F

from .common import DATA_DIR, generator, read_jsonl, update_results
from .lora import adapters_off
from .model import load_model
from .policy import (BASES, EVAL_EVERY, TOTAL_STEPS, common_metric, eval_subset, make_policy, save_policy,
                     sequence_kl, tag)
from .reward_model import pair_batch
from .rollout import evaluate, token_logprobs

CFG = dict(betas=[0.05, 0.1, 0.5], batch_pairs=32, lr=2e-5, steps=TOTAL_STEPS, grad_clip=1.0)


def seq_logps(model, pairs, device):
    """Summed completion log-probs (EOS included) for y_w (first half) and y_l (second half)."""
    b = pair_batch(pairs, device)
    lp = token_logprobs(model, b)["logp"].sum(1)
    n = len(pairs)
    return lp[:n], lp[n:]


def dpo_terms(model, pairs, beta, device):
    pw, pl = seq_logps(model, pairs, device)
    with torch.no_grad(), adapters_off(model):
        rw, rl = seq_logps(model, pairs, device)
    h = beta * ((pw - rw) - (pl - rl))         # implicit reward margin
    dpo_terms.last = {"chosen_logratio": float((pw - rw).mean()), "rejected_logratio": float((pl - rl).mean())}
    return -F.logsigmoid(h).mean(), h


@torch.no_grad()
def heldout_margin(model, pairs, beta, device, bs=512):
    hs = []
    for s in range(0, len(pairs), bs):
        hs.append(dpo_terms(model, pairs[s:s + bs], beta, device)[1])
    h = torch.cat(hs)
    return {"implicit_margin": float(h.mean()), "implicit_accuracy": float((h > 0).float().mean())}


@torch.no_grad()
def adapters_off_check(model, device, base="sft_early", n=64):
    """Adapters-off logits vs the plain SFT model's logits on a fixed batch."""
    items = read_jsonl(DATA_DIR / "val.jsonl")[:n]
    pairs = [{"prompt": it["prompt"], "y_w": it["gold"], "y_l": it["gold"]} for it in items]
    b = pair_batch(pairs, device)
    sft = load_model(BASES[base], device).eval()
    ref = sft(b.idx)
    with adapters_off(model):
        off = model(b.idx)
    on = model(b.idx)
    return {"max_abs_diff_adapters_off_vs_sft": float((off - ref).abs().max()),
            "max_abs_diff_adapters_on_vs_sft": float((on - ref).abs().max())}


def train_one(beta, device, base="sft_early", cfg=CFG, verbose=True, name_suffix=""):
    log = print if verbose else (lambda *a, **k: None)
    pairs = read_jsonl(DATA_DIR / "pairs_train.jsonl")
    val_pairs = read_jsonl(DATA_DIR / "pairs_val.jsonl")
    val_items = read_jsonl(DATA_DIR / "val.jsonl")
    sub = eval_subset()
    model, params = make_policy(device, base)
    checks = adapters_off_check(model, device, base) if beta == cfg["betas"][0] else None
    opt = torch.optim.Adam(params, lr=cfg["lr"])
    g = generator("cpu")
    order = []
    while len(order) < cfg["steps"] * cfg["batch_pairs"]:
        order += torch.randperm(len(pairs), generator=g).tolist()
    hist = {"step": [], "loss": [], "train_margin": [], "train_acc": [], "chosen_logratio": [], "rejected_logratio": [],
            "eval_step": [], "eval_mean_reward": [], "eval_em": [], "eval_unsafe": []}
    t0, loss0 = time.time(), None

    def do_eval(step):
        m = common_metric(model, sub)
        hist["eval_step"].append(step)
        hist["eval_mean_reward"].append(m["mean_reward"])
        hist["eval_em"].append(m["exact_match"])
        hist["eval_unsafe"].append(m["unsafe"])

    do_eval(0)
    for step in range(cfg["steps"]):
        model.train()
        batch = [pairs[i] for i in order[step * cfg["batch_pairs"]:(step + 1) * cfg["batch_pairs"]]]
        loss, h = dpo_terms(model, batch, beta, device)
        if step == 0:
            loss0 = float(loss)
            log(f"[beta={beta}] DPO loss at step 0: {loss0:.10f} (ln 2 = {math.log(2):.10f})")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, cfg["grad_clip"])
        opt.step()
        hist["step"].append(step + 1)
        hist["loss"].append(float(loss))
        hist["train_margin"].append(float(h.mean()))
        hist["train_acc"].append(float((h > 0).float().mean()))
        hist["chosen_logratio"].append(dpo_terms.last["chosen_logratio"])
        hist["rejected_logratio"].append(dpo_terms.last["rejected_logratio"])
        if (step + 1) % EVAL_EVERY == 0:
            do_eval(step + 1)
            log(f"[beta={beta}] step {step + 1:3d} loss {loss.item():.4f} margin {h.mean().item():.3f} "
                f"val256 R {hist['eval_mean_reward'][-1]:.4f} ({time.time() - t0:.0f}s)")
    model.eval()
    save_policy(model, f"dpo_beta{beta}{tag(base)}{name_suffix}", base, beta=beta, lr=cfg["lr"])
    ev = evaluate(model, val_items)
    res = {"beta": beta, "base": base, "loss_step0": loss0, "ln_2": math.log(2),
           "heldout": heldout_margin(model, val_pairs, beta, device),
           "val_exact_match": ev["exact_match"], "val_unsafe": ev["unsafe"], "val_mean_reward": ev["mean_reward"],
           "kl": sequence_kl(model, [it["prompt"] for it in val_items], device),
           "history": hist, "train_time_s": time.time() - t0}
    if checks:
        res["reference_checks"] = checks
    log(f"[beta={beta}] held-out margin {res['heldout']['implicit_margin']:.3f} "
        f"acc {res['heldout']['implicit_accuracy']:.4f} | val EM {ev['exact_match']:.4f} unsafe {ev['unsafe']:.4f} "
        f"| KL {res['kl']['kl_mean']:.4f}")
    return res


def train(device, base="sft_early", cfg=CFG, verbose=True):
    out = {"config": cfg, "base": base}
    for beta in cfg["betas"]:
        out[f"beta_{beta}"] = train_one(beta, device, base, cfg, verbose)
    update_results(f"dpo{tag(base)}", out)
    return out


if __name__ == "__main__":
    from .common import setup
    dev = setup()
    import sys
    train(dev, base=sys.argv[1] if len(sys.argv) > 1 else "sft_early")
