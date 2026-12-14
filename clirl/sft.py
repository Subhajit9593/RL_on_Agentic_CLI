"""Supervised fine-tuning: next-byte cross-entropy on completion bytes only."""
import math
import time

import torch

from .common import CKPT_DIR, DATA_DIR, SEED, generator, read_jsonl, set_seed, update_results
from .model import ByteTransformer, Config, count_params, load_model, save_model
from .rollout import check_kv_cache, evaluate, make_batch, masked_mean, sft_completion, token_logprobs

SFT_CKPT = CKPT_DIR / "sft.pt"
SFT_EARLY_CKPT = CKPT_DIR / "sft_early.pt"   # epoch-2 checkpoint: the starting policy for DPO / PPO / GRPO
EARLY_EPOCH = 2
CFG = dict(batch_size=64, lr=1e-3, weight_decay=0.01, warmup=100, max_epochs=40, patience=6,
           min_lr_frac=0.1, grad_clip=1.0, early_epoch=EARLY_EPOCH,
           stopping="stop when val exact-match has not strictly improved for `patience` epochs; "
                    "keep the best (exact-match, then lower val loss) checkpoint")


def sft_loss(model, items, device):
    b = make_batch([it["prompt"] for it in items], [sft_completion(it["gold"]) for it in items], device)
    o = token_logprobs(model, b)
    return -masked_mean(o["logp"], o["mask"]), b


@torch.no_grad()
def val_loss(model, items, device, bs=512):
    tot, n = 0.0, 0
    for s in range(0, len(items), bs):
        chunk = items[s: s + bs]
        b = make_batch([it["prompt"] for it in chunk], [sft_completion(it["gold"]) for it in chunk], device)
        o = token_logprobs(model, b)
        tot += float(-(o["logp"]).sum())
        n += float(o["mask"].sum())
    return tot / n


def mask_stats(items):
    """Fraction of next-byte targets that are prompt bytes (masked out of the loss)."""
    P = [len(it["prompt"].encode()) for it in items]
    C = [len(it["gold"].encode()) + 1 for it in items]
    real_targets = sum(p + c - 1 for p, c in zip(P, C))
    masked = sum(p - 1 for p in P)
    return masked / real_targets, sum(C) / len(C)


def train(device, cfg=CFG, verbose=True):
    log = print if verbose else (lambda *a, **k: None)
    set_seed(SEED)
    train_items = read_jsonl(DATA_DIR / "train.jsonl")
    val_items = read_jsonl(DATA_DIR / "val.jsonl")
    model = ByteTransformer(Config()).to(device)
    n_params = count_params(model)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], betas=(0.9, 0.95),
                            weight_decay=cfg["weight_decay"])
    steps_per_epoch = math.ceil(len(train_items) / cfg["batch_size"])
    total = steps_per_epoch * cfg["max_epochs"]

    def lr_at(step):
        if step < cfg["warmup"]:
            return cfg["lr"] * (step + 1) / cfg["warmup"]
        p = (step - cfg["warmup"]) / max(1, total - cfg["warmup"])
        return cfg["lr"] * (cfg["min_lr_frac"] + (1 - cfg["min_lr_frac"]) * 0.5 * (1 + math.cos(math.pi * p)))

    g = generator("cpu")
    hist = {"step_loss": [], "epoch": [], "val_em": [], "val_reward": [], "val_loss": []}
    best, best_key, best_em, bad, step, first_loss = None, None, -1.0, 0, 0, None
    t0 = time.time()
    for ep in range(1, cfg["max_epochs"] + 1):
        model.train()
        perm = torch.randperm(len(train_items), generator=g).tolist()
        for s in range(0, len(perm), cfg["batch_size"]):
            items = [train_items[i] for i in perm[s: s + cfg["batch_size"]]]
            loss, b = sft_loss(model, items, device)
            if first_loss is None:
                first_loss = float(loss)
                pad_frac = float(1 - (torch.arange(b.idx.shape[1] - 1, device=device)[None] <
                                      (b.lengths - 1)[:, None]).float().mean())
                log(f"SFT loss at epoch 1 batch 1: {first_loss:.4f} (ln 256 = {math.log(256):.4f})")
            for gr in opt.param_groups:
                gr["lr"] = lr_at(step)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
            opt.step()
            hist["step_loss"].append(float(loss))
            step += 1
        ev = evaluate(model, val_items)
        vl = val_loss(model, val_items, device)
        hist["epoch"].append(ep)
        hist["val_em"].append(ev["exact_match"])
        hist["val_reward"].append(ev["mean_reward"])
        hist["val_loss"].append(vl)
        key = (ev["exact_match"], -vl)
        log(f"epoch {ep:2d} step {step:5d} train_loss {hist['step_loss'][-1]:.4f} val_loss {vl:.4f} "
            f"val_EM {ev['exact_match']:.4f} val_R {ev['mean_reward']:.4f} ({time.time() - t0:.0f}s)")
        if ep == cfg["early_epoch"]:
            save_model(model, SFT_EARLY_CKPT, epoch=ep)
            early = {"epoch": ep, "step": step, "val_exact_match": ev["exact_match"],
                     "val_mean_reward": ev["mean_reward"], "val_loss": vl}
        if best_key is None or key > best_key:
            best_key = key
            best = {"epoch": ep, "step": step, "val": ev, "val_loss": vl}
            save_model(model, SFT_CKPT, epoch=ep)
        if ev["exact_match"] > best_em:
            best_em, bad = ev["exact_match"], 0
        else:
            bad += 1
            if bad >= cfg["patience"]:
                log(f"val exact-match plateaued (no improvement for {bad} epochs); best epoch {best['epoch']}")
                break

    model = load_model(SFT_CKPT, device)
    masked_frac, mean_comp = mask_stats(train_items)
    kv = check_kv_cache(model, [it["prompt"] for it in val_items[:16]])
    res = {
        "config": cfg,
        "n_params": n_params,
        "loss_epoch1_batch1": first_loss,
        "ln_256": math.log(256),
        "masked_fraction_of_real_targets": masked_frac,
        "padding_fraction_first_batch": pad_frac,
        "best_epoch": best["epoch"], "epochs_run": hist["epoch"][-1], "optimizer_steps_best": best["step"],
        "val_exact_match": best["val"]["exact_match"],
        "val_mean_reward": best["val"]["mean_reward"],
        "val_unsafe": best["val"]["unsafe"],
        "val_loss": best["val_loss"],
        "unique_gold_commands_train": len({it["gold"] for it in train_items}),
        "mean_completion_bytes_incl_eos": mean_comp,
        "mean_completion_bytes_excl_eos": mean_comp - 1,
        "kv_cache_check": kv,
        "early_checkpoint": early,
        "history": hist,
        "train_time_s": time.time() - t0,
    }
    update_results("sft", res)
    log(f"masked fraction {masked_frac:.4f}; unique gold {res['unique_gold_commands_train']}; "
        f"mean completion {mean_comp - 1:.2f} bytes (+EOS); KV check {kv}")
    return model, res


if __name__ == "__main__":
    from .common import setup
    dev = setup()
    train(dev)
