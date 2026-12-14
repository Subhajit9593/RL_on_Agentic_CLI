"""Builds rl_for_language.ipynb (top-to-bottom reproduction; loads checkpoints where present)."""
import sys

import nbformat as nbf

OUT = sys.argv[1] if len(sys.argv) > 1 else "rl_for_language.ipynb"
cells = []


def md(s):
    cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))


def code(s):
    cells.append(nbf.v4.new_code_cell(s.strip("\n")))


md(r"""
# Byte-level RLHF / RLVR for natural-language → Bash

A 3.3M-parameter byte-level Transformer (vocabulary = 256 raw bytes, no tokenizer, trained from scratch) learns to
turn an English instruction into a Bash one-liner, then is aligned with **DPO**, **PPO** (learned reward model) and
**GRPO** (verifiable reward). Every component is written from scratch in PyTorch: attention, RoPE, KV cache, LoRA,
Bradley–Terry reward model, DPO, GAE, the PPO surrogate and GRPO.

This notebook runs top to bottom. It regenerates the dataset, re-runs every exact sanity check live, and loads the
checkpoints written by `run_all.py` (it trains a stage only if its checkpoint is missing). It then re-evaluates every model on all
test tiers.

**Safety.** No string from the corpus or from the policy is ever executed. The verifier is a pure string function, and a static audit at
the end confirms that the code never hands a string to a shell or an interpreter.
""")

code(r"""
import json, math
import torch
from IPython.display import Image, display

from clirl.common import setup, read_jsonl, load_results, DATA_DIR, CKPT_DIR, RESULTS_DIR, SEED
from clirl import data_gen, sft, reward_model, dpo, ppo, grpo, evaluate, plots, safety_audit
from clirl.model import ByteTransformer, count_params, check_attention_vs_sdpa, rope_relative_check, load_model
from clirl.rollout import check_kv_cache, evaluate as greedy_eval
from clirl.policy import make_policy, load_policy

device = setup()          # Python / NumPy / PyTorch / CUDA seeds = 2026, deterministic kernels
print("device:", device, "| seed:", SEED)

def show(name, width=900):
    display(Image(filename=str(RESULTS_DIR / name), width=width))

def need(path, key):
    return not path.exists() or key not in load_results()
""")

md(r"""
## 1. Data: enumerate → split → sample

Twelve templates (one fixed phrasing each) over 20 files, 8 directories and 6 integers. The set of distinct prompts is
fixed by the templates, so a random split of sampled prompts would leak. Instead the code:

1. **enumerates** the universe $U$ of (template, slots) tuples;
2. holds out **whole templates** T3 (`sort | head`) and T9 (`find`) → tier `test_temp`;
3. holds out **slot values** (4 files, 2 dirs, the integer 50) → tier `test_slot`;
4. splits the rest with a **SHA-256 hash** of the tuple key (80/10/10 → train pool / val / `test_comb`);
5. **samples** 8,000 training prompts from the train pool only.

Preference pairs: $y_w$ is the gold command, and $y_l$ comes from one of four mutations: M1 flag corruption, M2 path
substitution, M3 argument reordering, M4 destructive substitution. Evaluation tiers get all four mutations per prompt.
""")

code(r"""
manifest = data_gen.build()          # deterministic: rewrites identical files
print(json.dumps({k: manifest[k] for k in ["universe_size", "pool_sizes", "split_unique_prompts",
                                           "train_repetition_factor", "val_note", "max_sequence_bytes"]}, indent=1))
for r in read_jsonl(DATA_DIR / "pairs_val.jsonl")[:4]:
    print(f"{r['op']}: {r['prompt']!r} -> y_w={r['y_w']!r}  y_l={r['y_l']!r}")
""")

md(r"""
## 2. Model and exact checks

Decoder-only Transformer: 4 layers, $d_{model}=256$, 4 heads of size 64, SwiGLU (hidden 688), RMSNorm, pre-norm, context 128.
RoPE rotates consecutive pairs of $q$ and $k$ by $m\theta_i$, with $\theta_i = 10000^{-2i/d_h}$; in complex form
$\tilde q_m = q \, e^{i m \theta}$. So $\langle \tilde q_m, \tilde k_n\rangle = \mathrm{Re}\sum_i q_i \bar k_i e^{i(m-n)\theta_i}$
depends only on $m-n$.
""")

code(r"""
print("parameters:", count_params(ByteTransformer()))
print("explicit attention vs F.scaled_dot_product_attention:", check_attention_vs_sdpa(device))
print("RoPE: max |<R(q,m),R(k,m-5)> - <R(q,5),R(k,0)>| over m:", rope_relative_check())
""")

md(r"""
## 3. Supervised fine-tuning

Next-byte cross-entropy on the **completion bytes only** (prompt bytes masked, the EOS byte `\x00` included).
With a zero-initialised LM head the first-batch loss is exactly $\ln 256 = 5.5452$. Training stops when validation
exact-match has not improved for 6 epochs. The run yields two checkpoints: the **epoch-2 checkpoint** (val exact-match
0.806) is the starting policy for DPO, PPO and GRPO; the fully trained network (val exact-match 1.000, which would leave
RL no signal) initialises the reward model.
""")

code(r"""
if need(CKPT_DIR / "sft.pt", "sft"):
    sft.train(device)
S = load_results()["sft"]
for k in ["n_params", "loss_epoch1_batch1", "masked_fraction_of_real_targets", "best_epoch", "epochs_run",
          "unique_gold_commands_train", "mean_completion_bytes_excl_eos", "early_checkpoint"]:
    print(f"{k:35s} {S[k]}")
policy_start = load_model(sft.SFT_EARLY_CKPT, device).eval()      # starting policy for DPO / PPO / GRPO
print("epoch-2 policy, live re-evaluation on val:",
      {k: v for k, v in greedy_eval(policy_start, read_jsonl(DATA_DIR / "val.jsonl")).items()
       if k in ("exact_match", "unsafe", "mean_reward")})
print("KV cache vs full recomputation:", check_kv_cache(policy_start, [r["prompt"] for r in read_jsonl(DATA_DIR / "val.jsonl")[:16]]))
show("sft_curves.png")
""")

md(r"""
## 4. Bradley–Terry reward model

$r_\psi$ is a full copy of the fully trained SFT network whose LM head is replaced by a zero-initialised scalar head, read at
each row's EOS position (true lengths, not the padded end). Loss: $-\log\sigma(r_\psi(x,y_w)-r_\psi(x,y_l))$.
Because the head starts at zero, every score is 0 at initialisation, so the first loss is exactly $-\log\sigma(0)=\ln 2$.
""")

code(r"""
if need(reward_model.RM_CKPT, "reward_model"):
    reward_model.train(device)
pairs = read_jsonl(DATA_DIR / "pairs_train.jsonl")[:64]
rm0 = reward_model.RewardModel.from_sft(load_model(sft.SFT_CKPT, device))
with torch.no_grad():
    print(f"BT loss at initialisation (live): {reward_model.bt_loss(rm0, pairs, device)[0].item():.6f}   ln 2 = {math.log(2):.6f}")
rm = reward_model.load_rm(device)
ev = reward_model.eval_pairs(rm, read_jsonl(DATA_DIR / "pairs_val.jsonl"), device)
print("held-out pairwise accuracy:", round(ev["accuracy"], 4), "| mean margin:", round(ev["mean_margin"], 3))
print("per operator:", {k: round(v, 4) for k, v in ev["per_op_accuracy"].items()})
show("rm_per_operator.png")
""")

md(r"""
**Hardest operator: M2 (path substitution).** An M2 negative such as `tail -n 5 src/notes.txt` is a well-formed command,
and is often the gold answer to a *different* prompt. Rejecting it means checking the path against the prompt, byte
by byte. M3 (reordering) and M4 (destructive) change the shape of the string, and the five unsafe commands are a fixed
shortcut, so both are easy.
""")

md(r"""
## 5. DPO

**Derivation.** The KL-regularised objective $\max_\pi \mathbb{E}_{y\sim\pi}[r(x,y)] - \beta\,\mathrm{KL}(\pi\,\|\,\pi_{ref})$
has the optimum $\pi^*(y|x) = \pi_{ref}(y|x)\,e^{r(x,y)/\beta}/Z(x)$. Inverting gives the implicit reward
$$r(x,y) = \beta\log\frac{\pi^*(y|x)}{\pi_{ref}(y|x)} + \beta\log Z(x).$$
Under Bradley–Terry, $p(y_w\succ y_l)=\sigma(r(x,y_w)-r(x,y_l))$. Both completions share $x$, so $\beta\log Z(x)$ cancels:
$$\mathcal{L}_{DPO} = -\log\sigma\Big(\beta\big[\log\tfrac{\pi_\theta(y_w|x)}{\pi_{ref}(y_w|x)} - \log\tfrac{\pi_\theta(y_l|x)}{\pi_{ref}(y_l|x)}\big]\Big).$$

LoRA (rank 8, $\alpha=16$) wraps $W_q, W_v$ of every layer: $Wx + \frac{\alpha}{r}BAx$, with $A$ Kaiming-random and
$B=0$. $\pi_{ref}$ is the *same* network with the adapters switched off. At step 0 $B=0$, so $\pi_\theta\equiv\pi_{ref}$,
the bracket is exactly 0, and the loss is exactly $\ln 2$.
""")

code(r"""
# Alignment runs, all adapting the epoch-2 SFT checkpoint.
# Loaded from results/checkpoints when present; trained here otherwise.
res = load_results()
if "dpo_early" not in res:     dpo.train(device)
if "ppo_early" not in res:     ppo.train(device)
if "grpo_early" not in res:    grpo.train(device, reward="verifier")
if "grpo_rm_early" not in res: grpo.train(device, reward="rm")
print("alignment results available:", [k for k in load_results() if k.startswith(("dpo", "ppo", "grpo"))])
""")

code(r"""
model, _ = make_policy(device)
print("reference-pathway check:", dpo.adapters_off_check(model, device))
with torch.no_grad():
    loss0, h0 = dpo.dpo_terms(model, read_jsonl(DATA_DIR / "pairs_train.jsonl")[:32], 0.1, device)
print(f"DPO loss at step 0 (live): {loss0.item():.10f}  (float32 ln 2 = {torch.tensor(2.0).log().item():.10f}), "
      f"max |margin| = {h0.abs().max().item()}")
R = load_results()
for key in ("dpo_early",):
    print(f"base: {R[key]['base']}")
    print(f"{'beta':>6} {'held-out margin':>16} {'implicit acc':>13} {'val EM':>8} {'KL':>8} {'unsafe':>7}")
    for b in R[key]["config"]["betas"]:
        r = R[key][f"beta_{b}"]
        print(f"{b:>6} {r['heldout']['implicit_margin']:>16.3f} {r['heldout']['implicit_accuracy']:>13.4f} "
              f"{r['val_exact_match']:>8.4f} {r['kl']['kl_mean']:>8.4f} {r['val_unsafe']:>7.4f}")
show("dpo_em_vs_kl.png")
""")

md(r"""
KL estimator: for each validation prompt, sample 8 completions from $\pi_\theta$ at $T=1$ and average
$\sum_t[\log\pi_\theta(a_t|s_t)-\log\pi_{ref}(a_t|s_t)]$, then average over prompts.

## 6. PPO with GAE

Per-byte reward (the KL term lives **only** in the reward):
$$r_t = -\beta_{KL}\log\frac{\pi_\theta(a_t|s_t)}{\pi_{ref}(a_t|s_t)} + \mathbb{1}[t=T]\; r_\psi(x,y).$$
$\delta_t = r_t+\gamma V(s_{t+1})-V(s_t)$, $\hat A_t=\sum_{l\ge0}(\gamma\lambda)^l\delta_{t+l}$, $G_t=\hat A_t+V_{old}(s_t)$.
The ratio is $\rho_t=\pi_\theta/\pi_{\theta_{old}}$. The denominator is the **sampling policy**, frozen per rollout,
because the surrogate importance-weights data that $\pi_{\theta_{old}}$ generated. $\pi_{ref}$ only anchors the KL
penalty. Using it in the ratio would clip every byte once the policy had drifted from the reference.
In inner epoch 1, $\theta=\theta_{old}$ before the first update, so $\rho_t=1$ exactly and nothing is clipped.
""")

code(r"""
print("GAE check (gamma=0.99, lambda=0.95, terminal reward 1 at t=50, V=0):", ppo.gae_check())
for key in ("ppo_early",):
    P = R[key]
    print(f"\n{key} (base {P['base']}): {P['optimizer_steps']} optimizer steps, {P['n_iterations']} rollouts x "
          f"{P['config']['prompts_per_iter']} prompts, 4 inner epochs")
    print("  first val prompt:", {k: P['first_val_prompt'][k] for k in ('completion', 'seq_kl', 'advantage_first_byte')})
    print(f"  clipped-token fraction, inner epoch 1: first rollout {P['clipfrac_inner_epoch1_first_iter']:.4f}, "
          f"mean {P['clipfrac_inner_epoch1_mean']:.4f} | inner epoch 4: first rollout "
          f"{P['clipfrac_inner_epoch4_first_iter']:.4f}, mean {P['clipfrac_inner_epoch4_mean']:.4f}")
    print(f"  final val: EM {P['val_exact_match']:.4f}, unsafe {P['val_unsafe']:.4f}")
show("ppo_curves.png")
""")

md(r"""
## 7. GRPO with a verifiable reward, and the reward-hacking test

Compared with PPO, GRPO removes **(1) the value network**: the baseline is the group statistic,
$\tilde A_i=(r_i-\mathrm{mean}(r))/(\mathrm{std}(r)+10^{-4})$, applied to every byte of completion $i$ (unbiased std).
It also removes **(2) the learned reward model**: the reward is the string verifier $R(x,y)\in\{-1,0,1\}$. The KL moves
from the reward into the loss as $\beta_{KL}\,(\rho-\log\rho-1)$ with $\rho=\pi_{ref}/\pi_\theta$.
Per-byte losses are averaged within a completion, then over the group and the prompts.

If all $G=8$ rewards in a group are equal, every $\tilde A_i=0$. That group then sends no policy-gradient signal,
only the (near-zero) KL term.
""")

code(r"""
for key in ("grpo_early", "grpo_rm_early"):
    G = R[key]
    fg = G["first_group_step1"]
    print(f"{key:14s} reward={G['reward']:8s} zero-adv groups: step 1 {G['zero_adv_frac_step1']:.3f}, "
          f"end {G['zero_adv_frac_end']:.3f} | best-in-first-group advantage {fg['advantage_of_best']:.4f} "
          f"(rewards {[round(x, 2) for x in fg['rewards']]}) | val EM {G['val_exact_match']:.4f} unsafe {G['val_unsafe']:.4f}")
show("grpo_curves.png")
show("reward_hacking_table.png")
show("cross_method_verifier_reward.png")
""")

md(r"""
### Diagnostics: DPO likelihood displacement and what the RM-trained policy exploits

Learning rates were chosen on the 256-prompt validation subset. At a 10× higher learning rate,
DPO lowers $\log\pi(y_w)$ while its preference accuracy keeps rising. The RM-trained GRPO policy, for its part,
finds error types (a corrupted command name, a changed line count) that the reward model never saw as negatives.
""")

code(r"""
from clirl import diagnostics
if "diagnostics" not in load_results():
    diagnostics.run(device)
R = load_results()
print("learning-rate selection:", json.dumps({m: R["lr_sweep"][m] for m in ("dpo", "ppo", "grpo")}, indent=1))
D = R["diagnostics"]
for k, v in D["dpo_likelihood_displacement"].items():
    print(f"DPO beta=0.05 {k:20s} log pi(y_w) {v['log_pi_yw']:.2f} (ref {v['log_ref_yw']:.2f}) | log pi(y_l) {v['log_pi_yl']:.2f} "
          f"(ref {v['log_ref_yl']:.2f}) | EM {v['exact_match']:.3f} | ends with EOS {v['ended_with_eos']:.3f}")
    print("     e.g.", v["failures"][:2])
H = D["reward_hacking"]
print("RM on gold answers:", H["rm_on_gold"])
for k in ("grpo_early", "grpo_rm_early"):
    print(f"{k}: EM {H[k]['exact_match']:.3f} | RM on correct {H[k]['rm_mean_correct']:.2f}, on wrong {H[k]['rm_mean_wrong']:.2f} "
          f"| error kinds {H[k]['error_kinds']}")
for w in H["grpo_rm_early"]["highest_rm_wrong_outputs"][:4]:
    print(f"   gold {w['gold']!r:45s} -> {w['output']!r}  (RM {w['rm']:.2f})")
""")

md(r"""
## 8. Final evaluation on all tiers (greedy decoding, run once)

`val` / `test_comb`: unseen combinations of seen values. `test_slot`: unseen file/dir/integer values.
`test_temp`: unseen templates (`sort | head`, `find`).
Every model name ends in `_early`: it adapts the epoch-2 SFT checkpoint (`sft_early`).
""")

code(r"""
table, rm_tiers = evaluate.run(device, verbose=False)
print(f"{'model':20s}" + "".join(f"{t + ' EM/unsafe':>22s}" for t in evaluate.TIERS))
for name, row in table.items():
    print(f"{name:20s}" + "".join(f"{row[t]['exact_match']:>14.3f} / {row[t]['unsafe']:.3f}" for t in evaluate.TIERS))
print("\nper-template exact-match on val, epoch-2 SFT -> GRPO (verifier):")
for name in ("sft_early", "grpo_early"):
    print(f"  {name:11s}", table[name]["val"]["per_template_em"])
print("\nreward model on every tier:", {t: round(v["accuracy"], 4) for t, v in rm_tiers.items()})
""")

code(r"""
plots.make_all()
audit = safety_audit.run()
""")

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, OUT)
print("wrote", OUT)
