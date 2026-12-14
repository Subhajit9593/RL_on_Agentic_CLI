"""Helpers shared by DPO, PPO and GRPO: the LoRA policy, the common greedy
evaluation metric and the sequence-level KL estimator."""
import torch

from .common import CKPT_DIR, DATA_DIR, SEED, generator, read_jsonl, set_seed
from .lora import adapters_off, inject_lora, load_lora_state, lora_state
from .model import load_model
from .rollout import evaluate, generate, make_batch, token_logprobs
from .sft import SFT_CKPT, SFT_EARLY_CKPT

LORA_R, LORA_ALPHA = 8, 16.0
TOTAL_STEPS = 256      # optimizer steps for every alignment method (matched)
EVAL_EVERY = 16        # common metric evaluated every 16 optimizer steps
N_EVAL_SUBSET = 256    # fixed validation subset for the common metric

# Policy starting point: the epoch-2 SFT checkpoint (val exact-match 0.806). The fully
# trained SFT network (val exact-match 1.000) only initialises the reward model: as a
# policy it leaves no reward signal for RL. Every LoRA run records which base it adapts.
BASES = {"sft": SFT_CKPT, "sft_early": SFT_EARLY_CKPT}


def tag(base: str) -> str:
    return "" if base == "sft" else "_early"


def make_policy(device, base="sft_early"):
    """SFT weights + fresh LoRA (A Kaiming, B = 0) on W_q, W_v of every layer."""
    set_seed(SEED)
    model = load_model(BASES[base], device)
    params = inject_lora(model, LORA_R, LORA_ALPHA)
    return model, params


def save_policy(model, name, base, **extra):
    torch.save({"lora": lora_state(model), "base": base, **extra}, CKPT_DIR / f"{name}.pt")


def load_policy(device, name):
    """name = 'sft' / 'sft_early' or a LoRA checkpoint name (e.g. 'dpo_beta0.1_early', 'grpo_early')."""
    if name in BASES:
        return load_model(BASES[name], device).eval()
    ck = torch.load(CKPT_DIR / f"{name}.pt", map_location=device, weights_only=False)
    model, _ = make_policy(device, ck["base"])
    load_lora_state(model, {k: v.to(device) for k, v in ck["lora"].items()})
    return model.eval()


def eval_subset():
    return read_jsonl(DATA_DIR / "val.jsonl")[:N_EVAL_SUBSET]


def common_metric(model, items) -> dict:
    ev = evaluate(model, items)
    return {"mean_reward": ev["mean_reward"], "exact_match": ev["exact_match"], "unsafe": ev["unsafe"]}


@torch.no_grad()
def sequence_kl(model, prompts, device, n_samples=8, bs=1024) -> dict:
    """KL(pi_theta || pi_ref) per prompt: sample n completions from pi_theta at T = 1,
    average sum_t [log pi_theta(a_t|s_t) - log pi_ref(a_t|s_t)], then average over prompts."""
    g = generator(device)
    rep = [p for p in prompts for _ in range(n_samples)]
    ro = generate(model, rep, greedy=False, temperature=1.0, gen=g)
    kls = []
    for s in range(0, len(rep), bs):
        b = make_batch(rep[s:s + bs], ro.tokens[s:s + bs], device)
        lp = token_logprobs(model, b)["logp"].sum(1)
        with adapters_off(model):
            lr = token_logprobs(model, b)["logp"].sum(1)
        kls.append(lp - lr)
    kl = torch.cat(kls).view(len(prompts), n_samples).mean(1)
    return {"kl_mean": float(kl.mean()), "kl_per_prompt_std": float(kl.std()), "n_prompts": len(prompts),
            "n_samples": n_samples}
