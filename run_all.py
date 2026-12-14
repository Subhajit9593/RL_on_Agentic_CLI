"""Run the full pipeline: data -> checks -> SFT -> reward model -> DPO -> PPO -> GRPO
(verifier) -> GRPO (learned RM) -> final evaluation -> diagnostics -> plots -> safety audit.

The alignment runs adapt the epoch-2 SFT checkpoint; the fully trained SFT network
initialises the reward model.

    python run_all.py                 # run every stage whose outputs are missing
    python run_all.py --force sft dpo # re-run the named stages
"""
import argparse
import time

from clirl import data_gen, diagnostics, dpo, evaluate, grpo, plots, ppo, reward_model, safety_audit, sft
from clirl.common import CKPT_DIR, DATA_DIR, load_results, setup, update_results
from clirl.model import ByteTransformer, check_attention_vs_sdpa, count_params, rope_relative_check

STAGES = ["data", "checks", "sft", "rm", "dpo", "ppo", "grpo", "grpo_rm", "eval", "diagnostics", "plots", "audit"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", nargs="*", default=[], choices=STAGES)
    ap.add_argument("--only", nargs="*", default=None, choices=STAGES)
    args = ap.parse_args()
    device = setup()
    res = load_results()
    todo = args.only or STAGES

    def need(stage, done):
        return stage in todo and (stage in args.force or not done)

    t0 = time.time()
    if need("data", (DATA_DIR / "manifest.json").exists()):
        data_gen.build()
    if need("checks", "model_checks" in res):
        update_results("model_checks", {"n_params": count_params(ByteTransformer()),
                                        **check_attention_vs_sdpa(device),
                                        "rope_relative_max_dev": rope_relative_check()})
    if need("sft", (CKPT_DIR / "sft.pt").exists() and "sft" in res):
        sft.train(device)
    if need("rm", (CKPT_DIR / "rm.pt").exists() and "reward_model" in res):
        reward_model.train(device)
    if need("dpo", "dpo_early" in res):
        dpo.train(device)
    if need("ppo", "ppo_early" in res):
        ppo.train(device)
    if need("grpo", "grpo_early" in res):
        grpo.train(device, reward="verifier")
    if need("grpo_rm", "grpo_rm_early" in res):
        grpo.train(device, reward="rm")
    if need("eval", "final_eval" in res):
        evaluate.run(device)
    if need("diagnostics", "diagnostics" in res):
        diagnostics.run(device)
    if "plots" in todo:
        plots.make_all()
    if "audit" in todo:
        update_results("safety_audit", safety_audit.run())
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
