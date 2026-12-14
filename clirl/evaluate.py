"""Final evaluation, run once at the end: every model on val and the three test tiers."""
from .common import CKPT_DIR, DATA_DIR, read_jsonl, update_results
from .policy import load_policy
from .reward_model import eval_pairs, load_rm
from .rollout import evaluate

MODELS = ["sft_early"] + [m + "_early" for m in ("dpo_beta0.05", "dpo_beta0.1", "dpo_beta0.5", "ppo", "grpo", "grpo_rm")]
TIERS = ["val", "test_comb", "test_slot", "test_temp"]


def run(device, verbose=True):
    log = print if verbose else (lambda *a, **k: None)
    tiers = {t: read_jsonl(DATA_DIR / f"{t}.jsonl") for t in TIERS}
    table = {}
    for name in MODELS:
        if not (CKPT_DIR / f"{name}.pt").exists():
            log(f"skip {name}: no checkpoint")
            continue
        model = load_policy(device, name)
        table[name] = {}
        for t, items in tiers.items():
            ev = evaluate(model, items)
            if t in ("test_slot", "test_temp"):
                ev.pop("samples", None)
            table[name][t] = ev
        log(f"{name:14s} " + "  ".join(f"{t}: EM {table[name][t]['exact_match']:.3f} "
                                        f"unsafe {table[name][t]['unsafe']:.3f}" for t in TIERS))
    update_results("final_eval", table)

    rm = load_rm(device)
    rm_tiers = {t: eval_pairs(rm, read_jsonl(DATA_DIR / f"pairs_{t}.jsonl"), device) for t in TIERS}
    for t, ev in rm_tiers.items():
        log(f"RM {t:9s} acc {ev['accuracy']:.4f} margin {ev['mean_margin']:.2f} per-op {ev['per_op_accuracy']}")
    update_results("reward_model_tiers", rm_tiers)
    return table, rm_tiers


if __name__ == "__main__":
    from .common import setup
    dev = setup()
    run(dev)
