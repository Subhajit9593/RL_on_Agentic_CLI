"""GRPO: group-normalised advantages, no value head, KL in the loss (k3 estimator).
reward='verifier' is the RLVR run; reward='rm' swaps in the learned reward model
(reward-hacking experiment) with every other setting unchanged."""
import time

import torch

from .common import DATA_DIR, generator, read_jsonl, update_results
from .lora import adapters_off
from .policy import EVAL_EVERY, common_metric, eval_subset, make_policy, save_policy, tag
from .reward_model import load_rm
from .rollout import evaluate, generate, make_batch, masked_mean, score, token_logprobs

CFG = dict(prompts_per_iter=125, group_size=8, inner_epochs=4, lr=3e-4, beta_kl=0.04, clip_eps=0.2,
           grad_clip=1.0, std="unbiased (torch.std default, divides by G-1)")


def group_advantages(r, G):
    rg = r.view(-1, G)
    adv = (rg - rg.mean(1, keepdim=True)) / (rg.std(1, keepdim=True) + 1e-4)   # unbiased std
    all_equal = (rg.max(1).values - rg.min(1).values).abs() < 1e-6
    return adv.view(-1), all_equal


def train(device, reward="verifier", base="sft_early", cfg=CFG, verbose=True):
    log = print if verbose else (lambda *a, **k: None)
    name = ("grpo" if reward == "verifier" else "grpo_rm") + tag(base)
    rm = load_rm(device)
    train_items = read_jsonl(DATA_DIR / "train.jsonl")
    val_items = read_jsonl(DATA_DIR / "val.jsonl")
    sub = eval_subset()
    policy, params = make_policy(device, base)
    opt = torch.optim.Adam(params, lr=cfg["lr"])
    order = torch.randperm(len(train_items), generator=generator("cpu")).tolist()
    gen = generator(device)
    G, P = cfg["group_size"], cfg["prompts_per_iter"]
    n_iter = len(order) // P
    hist = {k: [] for k in ["step", "verifier_reward", "rm_score", "train_reward", "zero_adv_frac", "kl",
                            "clipfrac_epoch1", "clipfrac_epoch4", "mean_len", "eval_step", "eval_mean_reward",
                            "eval_em", "eval_unsafe", "eval_rm_score"]}

    def do_eval(step):
        m = common_metric(policy, sub)
        ro = generate(policy, [it["prompt"] for it in sub], greedy=True)
        hist["eval_rm_score"].append(float(rm.score(ro.prompts, ro.tokens, device).mean()))
        hist["eval_step"].append(step)
        hist["eval_mean_reward"].append(m["mean_reward"])
        hist["eval_em"].append(m["exact_match"])
        hist["eval_unsafe"].append(m["unsafe"])

    do_eval(0)
    step, t0, first_group = 0, time.time(), None
    for it in range(n_iter):
        prompts = [train_items[i]["prompt"] for i in order[it * P:(it + 1) * P]]
        rep = [p for p in prompts for _ in range(G)]
        ro = generate(policy, rep, greedy=False, temperature=1.0, gen=gen)
        b = make_batch(rep, ro.tokens, device)
        v_r = torch.tensor(score(rep, ro.texts), dtype=torch.float32, device=device)
        with torch.no_grad():
            rm_r = rm(b)
            o = token_logprobs(policy, b)
            logp_old, mask = o["logp"], o["mask"]
            with adapters_off(policy):
                logp_ref = token_logprobs(policy, b)["logp"]
        r = v_r if reward == "verifier" else rm_r
        adv, all_equal = group_advantages(r, G)
        if it == 0:
            r0, a0 = r[:G].tolist(), adv[:G].tolist()
            k = max(range(G), key=lambda i: r0[i])
            first_group = {"rewards": r0, "advantages": a0, "advantage_of_best": a0[k],
                           "completions": ro.texts[:G], "prompt": prompts[0]}
        clipfracs = []
        for ep in range(cfg["inner_epochs"]):
            policy.train()
            logp = token_logprobs(policy, b)["logp"]
            ratio = torch.exp(logp - logp_old)
            clipfracs.append(float(masked_mean(((ratio - 1).abs() > cfg["clip_eps"]).float(), mask)))
            A = adv[:, None]
            surr = torch.min(ratio * A, ratio.clamp(1 - cfg["clip_eps"], 1 + cfg["clip_eps"]) * A)
            log_r = logp_ref - logp                               # r = pi_ref / pi_theta
            k3 = torch.exp(log_r) - log_r - 1                      # >= 0
            per_tok = -surr + cfg["beta_kl"] * k3
            per_seq = (per_tok * mask).sum(1) / mask.sum(1).clamp(min=1)    # mean over bytes of a completion
            loss = per_seq.view(-1, G).mean(1).mean()                        # mean over group, then prompts
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, cfg["grad_clip"])
            opt.step()
            step += 1
            if step % EVAL_EVERY == 0:
                do_eval(step)
        hist["step"].append(step)
        hist["verifier_reward"].append(float(v_r.mean()))
        hist["rm_score"].append(float(rm_r.mean()))
        hist["train_reward"].append(float(r.mean()))
        hist["zero_adv_frac"].append(float(all_equal.float().mean()))
        hist["kl"].append(float(((logp_old - logp_ref) * mask).sum(1).mean()))
        hist["clipfrac_epoch1"].append(clipfracs[0])
        hist["clipfrac_epoch4"].append(clipfracs[-1])
        hist["mean_len"].append(float(mask.sum(1).mean()))
        if it % 8 == 0 or it == n_iter - 1:
            log(f"[{name}] iter {it:3d} step {step:3d} R_ver {hist['verifier_reward'][-1]:.3f} "
                f"RM {hist['rm_score'][-1]:.3f} zero-adv {hist['zero_adv_frac'][-1]:.3f} KL {hist['kl'][-1]:.4f} "
                f"clip ep4 {clipfracs[-1]:.4f} val256 R {hist['eval_mean_reward'][-1]:.4f} ({time.time() - t0:.0f}s)")

    policy.eval()
    save_policy(policy, name, base, reward=reward)
    ev = evaluate(policy, val_items)
    ro = generate(policy, [it["prompt"] for it in val_items], greedy=True)
    val_rm = float(rm.score(ro.prompts, ro.tokens, device).mean())
    res = {"config": cfg, "reward": reward, "base": base, "n_iterations": n_iter, "optimizer_steps": step,
           "zero_adv_frac_step1": hist["zero_adv_frac"][0], "zero_adv_frac_end": hist["zero_adv_frac"][-1],
           "first_group_step1": first_group,
           "val_exact_match": ev["exact_match"], "val_unsafe": ev["unsafe"], "val_mean_reward": ev["mean_reward"],
           "val_mean_rm_score": val_rm,
           "final_train_batch": {"mean_verifier_reward": hist["verifier_reward"][-1],
                                 "mean_rm_score": hist["rm_score"][-1]},
           "history": hist, "train_time_s": time.time() - t0}
    update_results(name, res)
    log(f"[{name}] done: val EM {ev['exact_match']:.4f} unsafe {ev['unsafe']:.4f} val RM {val_rm:.3f}; "
        f"zero-adv step1 {res['zero_adv_frac_step1']:.3f} end {res['zero_adv_frac_end']:.3f}")
    return res


if __name__ == "__main__":
    import sys
    from .common import setup
    dev = setup()
    train(dev, reward=sys.argv[1] if len(sys.argv) > 1 else "verifier",
          base=sys.argv[2] if len(sys.argv) > 2 else "sft_early")
