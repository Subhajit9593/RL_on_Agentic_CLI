"""Bradley-Terry reward model: a full copy of the SFT network whose LM head is
replaced by a zero-initialised scalar head, read at each row's EOS position."""
import copy
import math
import time
from collections import defaultdict

import torch
import torch.nn as nn
import torch.nn.functional as F

from .common import CKPT_DIR, DATA_DIR, SEED, generator, read_jsonl, set_seed, update_results
from .model import ByteTransformer, Config, load_model
from .rollout import Batch, make_batch, sft_completion
from .sft import SFT_CKPT

RM_CKPT = CKPT_DIR / "rm.pt"
CFG = dict(batch_pairs=64, lr=1e-4, weight_decay=0.01, epochs=8, evals_per_epoch=2, grad_clip=1.0)
OPS = ["M1", "M2", "M3", "M4"]


class RewardModel(nn.Module):
    def __init__(self, net: ByteTransformer):
        super().__init__()
        self.net = net

    @classmethod
    def from_sft(cls, sft: ByteTransformer):
        net = copy.deepcopy(sft)
        net.lm_head = nn.Linear(net.cfg.d_model, 1, bias=True).to(next(sft.parameters()).device)
        nn.init.zeros_(net.lm_head.weight)
        nn.init.zeros_(net.lm_head.bias)
        return cls(net)

    def forward(self, b: Batch):
        out = self.net(b.idx)[..., 0]                                   # [B, L]
        return out[torch.arange(len(out), device=out.device), b.lengths - 1]   # EOS (last real) byte

    @torch.no_grad()
    def score(self, prompts, completions, device, bs=1024):
        out = []
        for s in range(0, len(prompts), bs):
            out.append(self(make_batch(prompts[s:s + bs], completions[s:s + bs], device)))
        return torch.cat(out)


def save_rm(rm, path=RM_CKPT, **extra):
    torch.save({"cfg": rm.net.cfg.__dict__, "state": rm.net.state_dict(), **extra}, path)


def load_rm(device, path=RM_CKPT) -> RewardModel:
    ck = torch.load(path, map_location=device, weights_only=False)
    net = ByteTransformer(Config(**ck["cfg"]))
    net.lm_head = nn.Linear(net.cfg.d_model, 1, bias=True)
    net.load_state_dict(ck["state"])
    rm = RewardModel(net.to(device)).eval()
    for p in rm.parameters():
        p.requires_grad_(False)
    return rm


def pair_batch(pairs, device):
    prompts = [p["prompt"] for p in pairs]
    comps = [sft_completion(p["y_w"]) for p in pairs] + [sft_completion(p["y_l"]) for p in pairs]
    return make_batch(prompts + prompts, comps, device)


def bt_loss(rm, pairs, device):
    r = rm(pair_batch(pairs, device))
    n = len(pairs)
    return -F.logsigmoid(r[:n] - r[n:]).mean(), r[:n], r[n:]


@torch.no_grad()
def eval_pairs(rm, pairs, device, bs=512) -> dict:
    rw, rl = [], []
    for s in range(0, len(pairs), bs):
        _, a, b = bt_loss(rm, pairs[s:s + bs], device)
        rw.append(a)
        rl.append(b)
    rw, rl = torch.cat(rw).cpu(), torch.cat(rl).cpu()
    correct = (rw > rl).float()
    margin = rw - rl
    by_op = defaultdict(list)
    for p, c, m in zip(pairs, correct.tolist(), margin.tolist()):
        by_op[p["op"]].append((c, m))
    return {"n_pairs": len(pairs), "accuracy": float(correct.mean()), "mean_margin": float(margin.mean()),
            "loss": float(-F.logsigmoid(margin).mean()),
            "per_op_accuracy": {o: sum(c for c, _ in v) / len(v) for o, v in sorted(by_op.items())},
            "per_op_margin": {o: sum(m for _, m in v) / len(v) for o, v in sorted(by_op.items())},
            "mean_r_w": float(rw.mean()), "mean_r_l": float(rl.mean())}


def train(device, cfg=CFG, verbose=True):
    log = print if verbose else (lambda *a, **k: None)
    set_seed(SEED)
    pairs = read_jsonl(DATA_DIR / "pairs_train.jsonl")
    val_pairs = read_jsonl(DATA_DIR / "pairs_val.jsonl")
    rm = RewardModel.from_sft(load_model(SFT_CKPT, device))
    for p in rm.parameters():
        p.requires_grad_(True)
    opt = torch.optim.AdamW(rm.parameters(), lr=cfg["lr"], betas=(0.9, 0.95), weight_decay=cfg["weight_decay"])
    g = generator("cpu")
    steps_per_epoch = math.ceil(len(pairs) / cfg["batch_pairs"])
    eval_at = {round(steps_per_epoch * k / cfg["evals_per_epoch"]) for k in range(1, cfg["evals_per_epoch"] + 1)}
    hist = {"step": [], "loss": [], "eval_step": [], "val_acc": [], "val_margin": []}
    best, step, first_loss, t0 = None, 0, None, time.time()
    for ep in range(1, cfg["epochs"] + 1):
        perm = torch.randperm(len(pairs), generator=g).tolist()
        for i, s in enumerate(range(0, len(perm), cfg["batch_pairs"])):
            rm.train()
            loss, _, _ = bt_loss(rm, [pairs[j] for j in perm[s:s + cfg["batch_pairs"]]], device)
            if first_loss is None:
                first_loss = float(loss)
                log(f"RM loss at epoch 1 batch 1: {first_loss:.6f} (ln 2 = {math.log(2):.6f})")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(rm.parameters(), cfg["grad_clip"])
            opt.step()
            step += 1
            hist["step"].append(step)
            hist["loss"].append(float(loss))
            if (i + 1) in eval_at:
                rm.eval()
                ev = eval_pairs(rm, val_pairs, device)
                hist["eval_step"].append(step)
                hist["val_acc"].append(ev["accuracy"])
                hist["val_margin"].append(ev["mean_margin"])
                log(f"ep {ep} step {step:4d} loss {loss.item():.4f} val_acc {ev['accuracy']:.4f} "
                    f"margin {ev['mean_margin']:.2f} per-op {ev['per_op_accuracy']} ({time.time() - t0:.0f}s)")
                key = (ev["accuracy"], ev["mean_margin"])
                if best is None or key > best[0]:
                    best = (key, step, ev)
                    save_rm(rm, step=step)
    rm = load_rm(device)
    train_stats = eval_pairs(rm, pairs, device)
    res = {"config": cfg, "loss_epoch1_batch1": first_loss, "ln_2": math.log(2), "best_step": best[1],
           "val": best[2], "train_pairs": train_stats, "history": hist, "train_time_s": time.time() - t0}
    update_results("reward_model", res)
    log(f"best val step {best[1]}: acc {best[2]['accuracy']:.4f}, margin {best[2]['mean_margin']:.3f}, "
        f"per-op {best[2]['per_op_accuracy']}")
    return rm, res


if __name__ == "__main__":
    from .common import setup
    dev = setup()
    train(dev)
