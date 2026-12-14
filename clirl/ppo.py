"""PPO with GAE and a per-byte KL penalty in the reward, LoRA + value head."""
import time

import torch
import torch.nn as nn

from .common import DATA_DIR, generator, read_jsonl, update_results
from .lora import adapters_off
from .policy import EVAL_EVERY, common_metric, eval_subset, make_policy, save_policy, tag
from .reward_model import load_rm
from .rollout import evaluate, generate, make_batch, masked_mean, score, token_logprobs

CFG = dict(prompts_per_iter=125, inner_epochs=4, lr=3e-4, value_lr=1e-3, beta_kl=0.05, gamma=1.0, lam=0.95,
           clip_eps=0.2, c_v=0.5, c_e=0.0, grad_clip=1.0, whiten_advantages=True)


def gae(rewards, values, mask, gamma, lam):
    """A_t = sum_{l>=0} (gamma*lam)^l delta_{t+l},  delta_t = r_t + gamma V(s_{t+1}) - V(s_t),
    with V = 0 after the last real step. Tensors are left-aligned [B, T]; returns (A, G = A + V)."""
    B, T = rewards.shape
    adv = torch.zeros_like(rewards)
    last = torch.zeros(B, device=rewards.device, dtype=rewards.dtype)
    for t in reversed(range(T)):
        nxt_mask = mask[:, t + 1] if t + 1 < T else torch.zeros_like(last)
        next_v = values[:, t + 1] * nxt_mask if t + 1 < T else torch.zeros_like(last)
        delta = rewards[:, t] + gamma * next_v - values[:, t]
        last = (delta + gamma * lam * last * nxt_mask) * mask[:, t]
        adv[:, t] = last
    return adv, (adv + values) * mask


def gae_check() -> dict:
    """gamma = 0.99, lambda = 0.95, 50 steps indexed t = 1..50, reward 1 only at t = 50, V = 0.
    Closed form A_t = (gamma*lambda)^(50 - t)."""
    gamma, lam, T = 0.99, 0.95, 50
    r = torch.zeros(1, T, dtype=torch.float64)
    r[0, -1] = 1.0
    v = torch.zeros_like(r)
    adv, _ = gae(r, v, torch.ones_like(r), gamma, lam)
    t = torch.arange(1, T + 1, dtype=torch.float64)
    closed = (gamma * lam) ** (T - t)
    return {"A_40": float(adv[0, 39]), "closed_form_A_40": (gamma * lam) ** 10,
            "max_abs_deviation_all_t": float((adv[0] - closed).abs().max()),
            "indexing": "steps t = 1..50 stored at tensor index t-1; A_40 = adv[39]"}


def whiten(x, mask):
    m = masked_mean(x, mask)
    v = masked_mean((x - m) ** 2, mask)
    return (x - m) * torch.rsqrt(v + 1e-8) * mask


def rollout_tensors(policy, vhead, rm, prompts, tokens, cfg, device):
    """Everything computed once per rollout without gradients."""
    b = make_batch(prompts, tokens, device)
    with torch.no_grad():
        o = token_logprobs(policy, b, hidden=True)
        mask = o["mask"]
        logp_old = o["logp"]
        v_old = vhead(o["hidden"]).squeeze(-1) * mask
        with adapters_off(policy):
            logp_ref = token_logprobs(policy, b)["logp"]
        rm_score = rm(b)
        kl_tok = (logp_old - logp_ref) * mask
        rewards = -cfg["beta_kl"] * kl_tok
        last = (b.clens - 1).clamp(min=0)
        rewards[torch.arange(len(last), device=device), last] += rm_score
        adv, ret = gae(rewards, v_old, mask, cfg["gamma"], cfg["lam"])
    return b, dict(mask=mask, logp_old=logp_old, logp_ref=logp_ref, v_old=v_old, rm=rm_score,
                   kl_seq=kl_tok.sum(1), adv=adv, ret=ret)


def train(device, base="sft_early", cfg=CFG, verbose=True):
    log = print if verbose else (lambda *a, **k: None)
    rm = load_rm(device)
    train_items = read_jsonl(DATA_DIR / "train.jsonl")
    val_items = read_jsonl(DATA_DIR / "val.jsonl")
    sub = eval_subset()
    policy, lora_params = make_policy(device, base)
    vhead = nn.Linear(policy.cfg.d_model, 1).to(device)
    nn.init.zeros_(vhead.weight)
    nn.init.zeros_(vhead.bias)
    opt = torch.optim.Adam([{"params": lora_params, "lr": cfg["lr"]},
                            {"params": vhead.parameters(), "lr": cfg["value_lr"]}])
    order = torch.randperm(len(train_items), generator=generator("cpu")).tolist()
    gen = generator(device)
    n_iter = len(order) // cfg["prompts_per_iter"]          # one epoch over the train prompts
    hist = {k: [] for k in ["step", "verifier_reward", "rm_score", "kl", "clipfrac_epoch1", "clipfrac_epoch4",
                            "value_loss", "entropy", "mean_len", "eval_step", "eval_mean_reward", "eval_em",
                            "eval_unsafe"]}

    def do_eval(step):
        m = common_metric(policy, sub)
        hist["eval_step"].append(step)
        hist["eval_mean_reward"].append(m["mean_reward"])
        hist["eval_em"].append(m["exact_match"])
        hist["eval_unsafe"].append(m["unsafe"])

    do_eval(0)
    step, t0 = 0, time.time()
    for it in range(n_iter):
        prompts = [train_items[i]["prompt"] for i in order[it * cfg["prompts_per_iter"]:(it + 1) * cfg["prompts_per_iter"]]]
        ro = generate(policy, prompts, greedy=False, temperature=1.0, gen=gen)
        b, R = rollout_tensors(policy, vhead, rm, prompts, ro.tokens, cfg, device)
        mask = R["mask"]
        adv = whiten(R["adv"], mask) if cfg["whiten_advantages"] else R["adv"]
        clipfracs = []
        for ep in range(cfg["inner_epochs"]):
            policy.train()
            o = token_logprobs(policy, b, hidden=True, entropy=True)
            ratio = torch.exp(o["logp"] - R["logp_old"])
            clipfracs.append(float(masked_mean(((ratio - 1).abs() > cfg["clip_eps"]).float(), mask)))
            surr = torch.min(ratio * adv, ratio.clamp(1 - cfg["clip_eps"], 1 + cfg["clip_eps"]) * adv)
            pg_loss = -masked_mean(surr, mask)
            v = vhead(o["hidden"].detach()).squeeze(-1)       # value head reads the hidden states (stop-grad)
            v_loss = masked_mean((v - R["ret"]) ** 2, mask)
            ent = masked_mean(o["entropy"], mask)
            loss = pg_loss + cfg["c_v"] * v_loss - cfg["c_e"] * ent
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(lora_params, cfg["grad_clip"])
            opt.step()
            step += 1
            if step % EVAL_EVERY == 0:
                do_eval(step)
        vr = score(prompts, ro.texts)
        hist["step"].append(step)
        hist["verifier_reward"].append(sum(vr) / len(vr))
        hist["rm_score"].append(float(R["rm"].mean()))
        hist["kl"].append(float(R["kl_seq"].mean()))
        hist["clipfrac_epoch1"].append(clipfracs[0])
        hist["clipfrac_epoch4"].append(clipfracs[-1])
        hist["value_loss"].append(float(v_loss))
        hist["entropy"].append(float(ent))
        hist["mean_len"].append(float(mask.sum(1).mean()))
        if it % 8 == 0 or it == n_iter - 1:
            log(f"iter {it:3d} step {step:3d} R_ver {hist['verifier_reward'][-1]:.3f} RM {hist['rm_score'][-1]:.3f} "
                f"KL {hist['kl'][-1]:.4f} clip ep1 {clipfracs[0]:.4f} ep4 {clipfracs[-1]:.4f} "
                f"vloss {float(v_loss):.3f} val256 R {hist['eval_mean_reward'][-1]:.4f} ({time.time() - t0:.0f}s)")

    policy.eval()
    save_policy(policy, f"ppo{tag(base)}", base, vhead=vhead.state_dict())

    # First validation prompt: one sampled trajectory of the final policy.
    p0 = val_items[0]["prompt"]
    ro0 = generate(policy, [p0], greedy=False, temperature=1.0, gen=generator(device))
    _, R0 = rollout_tensors(policy, vhead, rm, [p0], ro0.tokens, cfg, device)
    first_prompt = {"prompt": p0, "completion": ro0.texts[0], "seq_kl": float(R0["kl_seq"][0]),
                    "advantage_first_byte": float(R0["adv"][0, 0]), "rm_score": float(R0["rm"][0]),
                    "value_first_byte": float(R0["v_old"][0, 0])}
    ev = evaluate(policy, val_items)
    res = {"config": cfg, "base": base, "n_iterations": n_iter, "optimizer_steps": step, "gae_check": gae_check(),
           "first_val_prompt": first_prompt,
           "clipfrac_inner_epoch1_mean": sum(hist["clipfrac_epoch1"]) / n_iter,
           "clipfrac_inner_epoch4_mean": sum(hist["clipfrac_epoch4"]) / n_iter,
           "clipfrac_inner_epoch1_first_iter": hist["clipfrac_epoch1"][0],
           "clipfrac_inner_epoch4_first_iter": hist["clipfrac_epoch4"][0],
           "val_exact_match": ev["exact_match"], "val_unsafe": ev["unsafe"], "val_mean_reward": ev["mean_reward"],
           "history": hist, "train_time_s": time.time() - t0}
    update_results(f"ppo{tag(base)}", res)
    log(f"PPO done: val EM {ev['exact_match']:.4f} unsafe {ev['unsafe']:.4f}; first val prompt {first_prompt}")
    return res


if __name__ == "__main__":
    from .common import setup
    dev = setup()
    import sys
    print(gae_check())
    train(dev, base=sys.argv[1] if len(sys.argv) > 1 else "sft_early")
