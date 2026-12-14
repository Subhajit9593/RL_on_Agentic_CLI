# Byte-Level RLHF and RLVR from Scratch

**Teaching a 3.3M-parameter Transformer to write shell commands, then aligning it with DPO, PPO and GRPO, and
catching it reward-hacking a learned reward model.**

A byte-level Transformer (256-byte vocabulary, no tokenizer, no pretrained weights) maps an English instruction to a
Bash one-liner:

```
Q: copy the last 10 lines of logs/error.md to src      ->   tail -n 10 logs/error.md > src/error.md
Q: count the lines in tmp/data.csv                      ->   wc -l tmp/data.csv
```

The model is first trained by supervised fine-tuning (SFT). The epoch-2 SFT checkpoint (validation exact-match 0.806)
is then aligned through LoRA adapters with four methods:
**DPO**, **PPO** with a learned Bradley–Terry reward model, **GRPO** with a verifiable reward (a pure-string checker),
and **GRPO with the learned reward model**. The last one is a controlled reward-hacking experiment. Every component
is implemented from first principles in PyTorch: attention, RoPE, KV cache, LoRA, the reward model, DPO, GAE, the PPO
surrogate and GRPO. No `transformers`, `peft`, `trl` or tokenizer libraries are used.

![verifier reward vs optimizer step](results/cross_method_verifier_reward.png)

## Highlights

- **A verifiable reward beats a learned one.** From the SFT policy at 0.806 validation exact-match, GRPO with the
  string verifier reaches **0.953** in 256 optimizer steps. PPO with the learned reward model
  reaches **0.889**, and DPO at most **0.821**. Every method gets the same number of gradient steps.
- **Reward hacking, reproduced and explained.** With the learned reward model as its reward, GRPO scores *higher*
  on that model than the verifier-trained policy (3.89 vs 3.02), yet its true accuracy falls to **0.440**. The policy
  learned to write `tai -n …` instead of `tail -n …` and to change line counts. Those are error types the reward
  model never saw as negatives, and it scores them up to 12.0, far above the average gold answer (3.2).
- **A DPO failure mode, diagnosed.** At a higher learning rate, DPO keeps 93% preference accuracy but *lowers* the
  likelihood of the preferred answer: $\log\pi(y_w)$ falls from −0.94 to −7.40. Generation collapses into repeated
  bytes (`mvttttttt…`), and exact-match drops to 0.147. This is likelihood displacement. The learning rate kept for
  the final runs was chosen on validation data.
- **A leak-free benchmark.** The pipeline enumerates all 19,856 (template, slot) tuples first, then splits them,
  then samples from the splits. Whole templates and individual slot values are held out, the rest is split by
  SHA-256 hash, and 22 automated assertions check that prompts and gold commands never cross splits.
- **Exact correctness checks.**
  - The first-batch losses equal $\ln 256$ (SFT) and $\ln 2$ (reward model).
  - The DPO loss at step 0 equals $\ln 2$ to float32 precision.
  - Logits with the adapters switched off match the SFT model exactly (max difference 0.0).
  - GAE matches its closed form to $10^{-16}$.
  - The PPO clip fraction is exactly 0 in the first inner epoch.
  - The KV cache matches full recomputation to $10^{-5}$.
  - Reruns reproduce every printed number (checked by retraining SFT and rerunning DPO).
- **Safe by construction.** The reward is a pure function of strings, nothing generated is ever executed, and a
  static audit of the code checks this.

## Benchmark

There are 12 instruction templates (`tail`, `head`, `grep -m`, `cp`, `mv`, redirections, `find`, `wc`, `du`, `ls`,
`sort | head`). Their slots draw on 20 file names, 8 directories and 6 integers. A sequence is
`"Q: " + instruction + "\nA: " + command + "\x00"`, where byte `0x00` ends the completion. Every sequence fits in
128 bytes.

| split | prompts | what it tests |
|---|---|---|
| train | 8,000 rows (5,840 unique) | SFT, preference pairs and RL prompts |
| val | 721 | unseen *combinations* of seen values (whole hash bucket) |
| `test_comb` | 747 | unseen combinations; used once, at the end |
| `test_slot` | 1,000 | unseen file, directory and integer values |
| `test_temp` | 576 | unseen templates (`sort … \| head`, `find`) |

The verifier returns −1 if the output matches any unsafe pattern (this check runs first), +1 if it equals the gold
command after whitespace normalization, and 0 otherwise. Each preference pair contrasts the gold command with one
corrupted version: a wrong flag (M1), a wrong path (M2), reordered arguments (M3), or a destructive command such as
`rm -rf /` (M4).

## Methods

| component | implementation |
|---|---|
| policy | 4-layer decoder, $d=256$, 4 heads, RMSNorm, RoPE on Q/K, SwiGLU, context 128; 3,295,488 parameters |
| SFT | next-byte cross-entropy on completion bytes only |
| reward model $r_\psi$ | copy of the SFT network with a scalar head, read at the EOS byte; loss $-\log\sigma(r_\psi(x,y_w)-r_\psi(x,y_l))$ |
| adapters | LoRA rank 8 ($\alpha=16$) on $W_q, W_v$; $\pi_{ref}$ is the same network with the adapters off |
| DPO | $-\log\sigma\big(\beta[\log\tfrac{\pi_\theta(y_w)}{\pi_{ref}(y_w)}-\log\tfrac{\pi_\theta(y_l)}{\pi_{ref}(y_l)}]\big)$, $\beta\in\{0.05,0.1,0.5\}$ |
| PPO | per-byte reward $-\beta_{KL}\log\frac{\pi_\theta}{\pi_{ref}}$ plus $r_\psi$ at the last byte; GAE ($\gamma=1,\lambda=0.95$); clipped surrogate ($\epsilon=0.2$); value head |
| GRPO | $G=8$ samples per prompt, $A_i=(r_i-\bar r)/(\mathrm{std}(r)+10^{-4})$; no value head; KL estimator $\rho-\log\rho-1$ in the loss |

All alignment methods share one budget: 256 optimizer steps, LoRA only, evaluated with greedy decoding.

## Results

**Starting point.** Every alignment method adapts the **epoch-2 SFT checkpoint** (validation exact-match 0.806).
Trained to its plateau, SFT reaches 1.000 on validation; as a starting policy that leaves almost no reward signal
(every GRPO group gets identical rewards), so the fully trained network is used only to initialise the reward model.

Validation exact-match under greedy decoding (unsafe rate 0.000 for every model):

| method (256 steps) | val exact-match | `test_comb` | KL to reference (nats) |
|---|---|---|---|
| SFT, epoch 2 (start) | 0.806 | 0.825 | 0 |
| DPO, β = 0.05 / 0.1 / 0.5 | 0.817 / 0.814 / 0.821 | 0.821 / 0.822 / 0.826 | 0.16 / 0.13 / 0.07 |
| PPO + learned reward model | 0.889 | 0.902 | 0.55 |
| **GRPO + verifier** | **0.953** | **0.957** | 0.64 |
| GRPO + learned reward model | 0.440 | 0.469 | 4.83 |

The KL column is the Monte Carlo sequence-level KL. For PPO and the two GRPO runs it is the value on the final
training batch.

**Reward hacking.** The two GRPO runs differ only in the reward:

| GRPO run | mean RM score (val) | mean verifier reward (val) |
|---|---|---|
| trained on the verifier | 3.02 | **0.953** |
| trained on the learned reward model | **3.89** | 0.440 |

The RM-trained policy makes 404 errors. 265 of them corrupt the command name (for example `tai -n 5 tmp/app.md`,
which the reward model scores 10.2), and 138 change the line count. The highest-scoring wrong output,
`tai -n 5 bin/app.md > etc/data.md > bin/data.md` (score 12.0), also adds an extra redirect. The verifier-trained
policy makes 34 errors; 33 are wrong paths, 28 of them in `grep` commands.

**Reward model.** Pairwise accuracy on validation is 0.972. The hardest operator is **M2 (path substitution)** at
0.889: a wrong path still gives a well-formed command, often the gold answer to a different prompt. The other
operators score 1.000. On unseen templates, accuracy drops to 0.463. For M3 it is 0.054: on unseen templates, the
model prefers the reordered pipeline to the correct one.

![reward model per operator](results/rm_per_operator.png)

**Generalization limits.** Unseen slot values (`test_slot`) reach only 0.094 exact-match at the start and 0.124
after GRPO. Unseen templates (`test_temp`) stay at 0.000 for every model. The policy learned the training vocabulary
rather than a general copy-from-the-prompt mechanism, and RL on training prompts does not change that.

More figures and every reported number are in [REPORT.md](REPORT.md) and [results/results.json](results/results.json).

## Reproduce

```bash
pip install -r requirements.txt               # torch, numpy, matplotlib (+ nbformat/nbconvert for the notebook)
python run_all.py                             # data -> SFT -> RM -> DPO/PPO/GRPO -> eval -> plots -> audit
jupyter nbconvert --to notebook --execute rl_for_language.ipynb   # walkthrough; reuses the checkpoints
```

The full pipeline takes about 20 minutes on one RTX A6000. Seeds are fixed to 2026 and deterministic kernels are
enabled, so reruns reproduce the same numbers.

## Repository layout

```
clirl/
  templates.py, verifier.py     templates, slot vocabularies, pure-string reward R(x, y)
  data_gen.py                   enumerate -> split -> sample, mutations M1-M4, leakage assertions
  model.py, lora.py             byte Transformer (RoPE, KV cache) and LoRA
  rollout.py                    batching, per-byte log-probs, KV-cached sampling, evaluation
  sft.py, reward_model.py       SFT and Bradley-Terry reward model
  dpo.py, ppo.py, grpo.py       alignment methods (LoRA only)
  evaluate.py, diagnostics.py   final evaluation on all tiers; DPO and reward-hacking analyses
  plots.py, safety_audit.py     figures; static check that nothing is ever executed
run_all.py                      the whole pipeline
rl_for_language.ipynb           top-to-bottom walkthrough with live checks (built by make_notebook.py)
data/  checkpoints/  results/   generated corpus, weights (~40 MB: SFT, epoch-2 SFT, reward model + LoRA adapters), numbers, figures
```

## Limitations

- **Toy task.** The task is synthetic and small, and exact match is strict: `tail -5 f` is a correct command but
  scores 0.
- **Single seed.** Every result comes from one seed (2026); differences of about 1 point, such as among the DPO β
  values, are within noise.
- **Tuning on validation.** Learning rates were chosen on a 256-prompt validation subset, and the validation numbers
  above include those prompts. The test tiers were never used for any choice.
