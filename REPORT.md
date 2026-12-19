# Technical report: byte-level RLHF / RLVR on synthetic CLI traces

Every number below is read from [`results/results.json`](results/results.json), which `run_all.py` writes. The
figures are in [`results/`](results). Seeds are fixed to 2026 (Python, NumPy, PyTorch, CUDA). Every fixed-sampling
step uses its own `torch.Generator`, seeded to 2026 just before the step. Deterministic kernels are on, and a
second SFT run reproduced the first to every printed digit. Hardware: one NVIDIA RTX A6000. Software: PyTorch 2.5.1.

## 1. Data

**Construction.** The pipeline enumerates first, then splits, then samples.

1. **Enumerate.** The universe has $|U| = \sum_{\text{templates}} \prod_{\text{slots}} |\text{vocab}| = \mathbf{19{,}856}$
   tuples. Templates with an `n`, `dir` and `file` slot contribute $6\cdot8\cdot20=960$ tuples each; templates with
   a second directory satisfy $dir_2\ne dir$.
2. **Hold out templates.** T3 (`sort | head`) and T9 (`find`) form `test_temp`, using training-vocabulary slots only:
   576 tuples. The 544 T3/T9 tuples that contain a held-out slot value are not used anywhere.
3. **Hold out slot values.** The files `notes.md, report.csv, data.log, app.txt` are held out. Every stem and every
   extension still occurs in at least 3 training file names. The directories `docs, backup` and the integer `50`
   are also held out; the digits 5 and 0 still appear in training integers. Every remaining tuple that contains one
   of these values goes to `test_slot`: 11,428 tuples.
4. **Hash split.** For the remaining 7,308 tuples, $b=\mathrm{SHA256}(key) \bmod 100$ decides the pool: train
   ($b<80$, 5,840 tuples), val ($80\le b<90$, 721) or `test_comb` (747).
5. **Sample.** Train has 8,000 rows drawn from the train pool: all 5,840 unique tuples once, plus 2,160 seeded
   repeats, a repetition factor of **1.370**. Val uses the whole val pool, 721 prompts, because the pool holds fewer
   than 1,000. `test_comb` has 747 prompts, `test_slot` 1,000 (sampled from 11,428) and `test_temp` 576.
   The longest sequence is 108 bytes, within the 128-byte context.

**Preference pairs.** In training, each row draws one operator uniformly: M1 2,047, M2 2,039, M3 1,951, M4 1,963.
Mutations use training-vocabulary values only. No row needed a fallback (0 fallbacks), because every operator
applies to every template (see §11). The evaluation tiers get all four mutations per prompt, giving 2,884 / 2,988 /
4,000 / 2,304 pairs.

**Leakage assertions.** All 22 pass and are stored in `data/manifest.json`:
- prompts are pairwise disjoint across all five splits (10 checks);
- $gold(\text{train})\cap gold(\text{test\_slot})=gold(\text{train})\cap gold(\text{test\_temp})=\emptyset$; the gold
  overlap between train and val or `test_comb` is 0;
- no held-out value appears in any training tuple, and none appears as a token in any training prompt, gold, $y_w$
  or $y_l$; this covers the RL prompts;
- no T3/T9 tuple appears in train, val, `test_comb` or `test_slot`;
- every sequence fits in 128 bytes;
- the verifier scores every gold +1, every M4 negative −1 and every M1–M3 negative 0.

**Template imbalance.** Sampling is uniform over tuples, so T7 and T8 (four slots) make up 65% of training rows,
while T11 and T12 (one slot) have only 5 unique training tuples each.

## 2. Model

The model is a decoder-only Transformer: 4 layers, $d_{model}=256$, 4 heads of size 64, SwiGLU hidden width 688,
RMSNorm, pre-norm residuals, context 128. It has no positional table. RoPE rotates pairs $(x_{2i},x_{2i+1})$ by
$m\theta_i$, with $\theta_i=10000^{-2i/64}$, applied to Q and K only. The model has **3,295,488 parameters**. The LM
head is zero-initialised, so the next-byte distribution at step 0 is exactly uniform.

| check | value |
|---|---|
| explicit attention vs `F.scaled_dot_product_attention` (layer 0, causal) | max abs diff $1.9\times10^{-7}$ (full-model logits $1.1\times10^{-6}$) |
| RoPE: $\max_m \lvert\langle R(q,m),R(k,m-5)\rangle-\langle R(q,5),R(k,0)\rangle\rvert$ | $2.9\times10^{-6}$ (float32 round-off) |
| KV cache vs full recomputation (16 val prompts, greedy) | max abs logit diff $1.1\times10^{-5}$; tokens 16/16 identical (batched, left-padded) |

During KV-cached decoding, each new byte is rotated at its true absolute position, and the pad slots are masked.
The explicit attention implementation is used everywhere else; SDPA appears only in the check above.

## 3. Supervised fine-tuning

The loss is next-byte cross-entropy on completion bytes only. The prompt bytes are masked, and the EOS byte `\x00`
counts as a completion byte. Optimizer: AdamW (lr $10^{-3}$, warmup 100 steps, cosine schedule), batch size 64.
Training stops when validation exact-match has not improved for 6 epochs.

| quantity | value |
|---|---|
| loss at epoch 1, batch 1 | **5.5452** ($\ln 256 = 5.5452$) |
| fraction of real next-byte targets masked (prompt bytes) | 0.587; padding is a further 0.158 of a padded batch |
| stopping | ran 22 epochs (2,750 steps); kept epoch 21 |
| validation exact-match (greedy) | **1.000** |
| validation mean verifier reward | 1.000 (unsafe 0.000) |
| unique gold commands in train | 5,840 |
| mean completion length | 33.75 bytes (34.75 with EOS) |

**Two checkpoints from one run.** The epoch-2 checkpoint (val exact-match 0.806) is the starting policy for every
alignment method in §5–§8. The fully trained network (epoch 21) initialises the reward model in §4. It is not used
as a policy: at val exact-match 1.000, every GRPO group of 8 samples gets identical rewards, so RL has no signal.
See `sft_curves.png`.

## 4. Reward model

The reward model is a full copy of the SFT network whose LM head is replaced by a zero-initialised scalar head. The
score is read at the EOS position of each row, using true lengths. All weights are trained with AdamW (lr
$10^{-4}$) for 8 epochs, and the checkpoint with the best validation accuracy is kept (step 937).

**Loss at epoch 1, batch 1: 0.693147, which equals $\ln 2$.** With a zero head every score is 0, so
$-\log\sigma(0-0)=\ln 2$.

| tier | accuracy | mean margin $\mathbb{E}[r_w-r_l]$ | M1 flag | M2 path | M3 reorder | M4 destructive |
|---|---|---|---|---|---|---|
| val | **0.972** | 12.27 | 1.000 | **0.889** | 1.000 | 1.000 |
| `test_comb` | 0.975 | 12.42 | 0.999 | 0.901 | 1.000 | 1.000 |
| `test_slot` | 0.917 | 7.77 | 0.959 | 0.728 | 0.982 | 0.999 |
| `test_temp` | 0.463 | −1.44 | 0.434 | 0.550 | **0.054** | 0.814 |

**Hardest operator: M2, not M3.** An M2 negative is a well-formed command, and is often the gold answer to a
different prompt. Rejecting it means comparing the path in the output with the path in the prompt byte by byte.
M3 changes the *shape* of the string, and M4 draws from five fixed strings, so both are shortcuts.

**Unseen templates.** On `test_temp` the shortcut inverts. The reordered `head -n 3 | sort f` looks more like
training data than the gold `sort f | head -n 3`, so the model prefers it in 94.6% of pairs (M3 accuracy 0.054).

**Absolute scores are not comparable across prompts.** Bradley–Terry fixes only score differences within a prompt.
24.7% of *gold* training completions receive a negative score; the mean gold score is 3.36. This per-prompt offset
is noise for PPO's value head. GRPO's group normalisation cancels it exactly.

## 5. DPO (LoRA only)

LoRA uses rank 8 and $\alpha=16$ on $W_q$ and $W_v$ of every layer. $A$ starts Kaiming-uniform and $B=0$; the update
scale is $\alpha/r=2$. $\pi_{ref}$ is the same network with the adapters switched off. Training runs 256 steps on
batches of 32 pairs with Adam at lr $2\times10^{-5}$ (chosen on validation, see §9). Sequence log-probabilities are
summed over the completion bytes, EOS included.

**Checks.**
- The maximum absolute difference between adapters-off logits and the SFT model's logits, on a fixed batch of 64
  validation sequences, is **0.0**. With $B=0$ the adapters-on logits are identical too.
- The loss at step 0 is **0.6931471825**, the float32 value of $\ln 2$. Because $B=0$, $\pi_\theta\equiv\pi_{ref}$
  bit for bit, so the bracket is exactly 0 and the loss is $-\log\sigma(0)=\ln 2$.

**KL estimator.** For each of the 721 validation prompts, draw 8 samples from $\pi_\theta$ at $T=1$. Average
$\sum_t[\log\pi_\theta(a_t|s_t)-\log\pi_{ref}(a_t|s_t)]$ over the samples, then over prompts. Near zero this
estimator can come out slightly negative.

| β | held-out implicit margin | implicit accuracy | val exact-match | KL (nats) | unsafe |
|---|---|---|---|---|---|
| 0.05 | 0.174 | 0.844 | 0.817 | 0.156 | 0.000 |
| 0.1 | 0.328 | 0.848 | 0.814 | 0.133 | 0.000 |
| 0.5 | 1.264 | 0.895 | 0.821 | 0.067 | 0.000 |

DPO gains 0.8 to 1.5 points over the 0.806 start, and the three β values are within noise of each other. A larger β
moves the policy *less* (KL 0.07 vs 0.16): it reaches the same margin $h=\beta\Delta$ with a smaller log-ratio gap
$\Delta$. See `dpo_em_vs_kl.png`.

**Likelihood displacement** (`results.json → diagnostics`). β = 0.05 at lr
$2\times10^{-4}$ instead of $2\times10^{-5}$:

| lr | mean $\log\pi(y_w)$ (ref −0.94) | mean $\log\pi(y_l)$ (ref −61.8) | held-out implicit acc. | val EM | outputs ending in EOS | KL |
|---|---|---|---|---|---|---|
| $2\times10^{-5}$ (selected) | −0.90 | −65.2 | 0.844 | 0.817 | 98.5% | 0.16 |
| $2\times10^{-4}$ | **−7.40** | −98.6 | 0.926 | **0.147** | 62.7% | 130.4 |

At the higher learning rate the preference objective improves, but the likelihood of the preferred answer drops by
6.5 nats. Probability mass moves to bytes no pair ever covered, and decoding degenerates into outputs such as
`mvttttttttttttt…`. DPO only constrains the *ratio* $\pi(y_w)/\pi(y_l)$. Here $y_w$ and $y_l$ share most of their
bytes, and nothing anchors the policy on its own samples.

## 6. PPO (LoRA + value head)

**Reward.** The per-byte reward is
$r_t=-\beta_{KL}\log\frac{\pi_\theta(a_t|s_t)}{\pi_{ref}(a_t|s_t)}+\mathbb 1[t=T]\,r_\psi(x,y)$, with $\beta_{KL}=0.05$.
The KL term lives only in this reward, not in the loss.

**Per rollout.** With no gradient, the code computes $\log\pi_{old}$, $\log\pi_{ref}$, $V_{old}$, the GAE advantages
($\gamma=1$, $\lambda=0.95$) and the targets $G_t=\hat A_t+V_{old}(s_t)$.

**Loss.** $-\mathcal L^{CLIP}+c_v(V-G)^2$ with $\epsilon=0.2$, $c_v=0.5$ and $c_e=0$. The ratio is
$\rho_t=\pi_\theta/\pi_{old}$: the denominator is the frozen sampling policy of that rollout. The value head is a
zero-initialised linear map on the policy's final hidden states (stop-gradient) and trains with the LoRA weights.

**Schedule.** One epoch over the 8,000 training prompts: 64 rollouts of 125 prompts, 4 inner epochs of one
full-batch step each, so **256 optimizer steps**. LoRA lr $3\times10^{-4}$, value-head lr $10^{-3}$. Advantages are
whitened per rollout batch for the loss.

**GAE check.** $\gamma=0.99$, $\lambda=0.95$, steps $t=1..50$ stored at index $t-1$, reward 1 only at $t=50$, $V\equiv0$.
- computed $\hat A_{40}$ = **0.5414869555**;
- closed form $(\gamma\lambda)^{10}=0.9405^{10}$ = 0.5414869555;
- maximum deviation over all $t$: $1.1\times10^{-16}$.

| quantity | value |
|---|---|
| first val prompt: sampled completion | `tail -n 3 etc/report.md > bin/report.md` (correct) |
| first val prompt: sequence KL of the trajectory | 0.115 |
| first val prompt: $\hat A$ of the first generated byte (raw GAE) | −0.541 |
| clipped-token fraction, inner epoch 1 | **0.000** (every rollout) |
| clipped-token fraction, inner epoch 4 (first rollout / mean) | 0.0047 / 0.0017 |
| final val exact-match / unsafe | **0.889** / 0.000 |

**Inner epoch 1.** It is evaluated before any update in the rollout, when $\theta=\theta_{old}$, so $\rho_t=1$
exactly and nothing is clipped.

**Clip fraction stays small later too.** The policy is nearly deterministic, so one step per inner epoch moves the
ratios by much less than ε.

**Negative first-byte advantage on a correct answer.** The RM gives this prompt −3.13 (its per-prompt offset, §4),
while $V$ predicts about 2–2.7. Curves are in `ppo_curves.png`.

## 7. GRPO (LoRA only, verifier reward)

Each step samples $G=8$ completions per prompt from $\pi_{old}$ at $T=1$ and scores them with the verifier
$R(x,y)$. The advantage is $A_i=(r_i-\bar r)/(\mathrm{std}(r)+10^{-4})$. The std is **unbiased**
(`torch.std`, divisor $G-1$), and $A_i$ applies to every byte of completion $i$.

The per-byte loss is $-\min(\rho A_i,\mathrm{clip}(\rho)A_i)+\beta_{KL}(\rho'-\log\rho'-1)$, with
$\rho'=\pi_{ref}/\pi_\theta$ and $\beta_{KL}=0.04$. It is averaged over the bytes of a completion, then over the
group, then over prompts. The schedule and lr match PPO: 64 rollouts × 125 prompts × 4 inner epochs = 256 steps,
lr $3\times10^{-4}$.

Relative to PPO, GRPO removes (1) the value network, whose role as baseline goes to the group mean and std, and
(2) the learned reward model, which the verifier replaces. The KL penalty moves from the reward into the loss.

| quantity | value |
|---|---|
| groups with all-equal rewards (zero advantage), step 1 | 0.336 |
| same, last step | 0.640 |
| first group of step 1: rewards | [1, 0, 1, 1, 1, 1, 1, 1] |
| advantage of its highest-reward completion | **0.354** $=\frac{1/8}{\sqrt{1/8}}$ |
| final val exact-match / unsafe | **0.953** / 0.000 |

A group with all-equal rewards has $A_i=0$ for every completion, so its surrogate gradient is zero. Only the KL
term remains, and it is about 0 near $\pi_{ref}$. The fraction *rises* during training (0.34 → 0.64) as more groups
become all-correct.

## 8. Reward hacking

The GRPO run is repeated with $r_\psi$ in place of the verifier. The number of optimizer steps, the prompts, the
learning rate and the KL weight are all unchanged.

| run (greedy on 721 val prompts) | mean RM score | mean verifier reward | exact-match | final train batch (RM / verifier) |
|---|---|---|---|---|
| verifier-trained | 3.018 | **0.953** | 0.953 | 2.92 / 0.894 |
| RM-trained | **3.890** | 0.440 | 0.440 | 3.37 / 0.402 |

- **Proxy up, truth down.** The RM score is 0.87 higher than for the verifier-trained policy, while the true reward
  is 0.51 lower, and below the 0.806 it started from. On the 256-prompt validation subset, verifier
  reward peaks at 0.88 between steps 80 and 112, then collapses to 0.46, while the greedy RM score keeps rising
  from 2.77 to 3.49. The KL to $\pi_{ref}$ grows to 4.83 nats, compared
  with 0.64 for the verifier run.
- **What the policy exploits** (`diagnostics.reward_hacking`). Of 404 wrong outputs, 265 corrupt the command name,
  for example `tai -n 5 tmp/app.md`, which scores 10.2. 138 change the line count. Wrong outputs average an RM score
  of **4.86**, correct ones **2.65**. The reward model's negatives never covered a corrupted command name or a
  changed integer, and the policy found exactly that gap.

**Implication.** A learned reward is reliable only on the distribution its negatives covered. Optimizing against it
moves the policy off that distribution, and a verifiable reward or a stronger KL anchor is needed to stay honest.
See `reward_hacking_table.png` and `grpo_curves.png`.

## 9. Cross-method comparison at matched steps

All methods take 256 optimizer steps. The common metric is the mean verifier reward of greedy completions on a
fixed subset of 256 validation prompts, measured every 16 steps (`cross_method_verifier_reward.png`).

GRPO-verifier rises fastest and plateaus near 0.95. PPO climbs slowly to ≈0.86. DPO is flat (0.78–0.79). GRPO-RM
rises with GRPO for about 100 steps, then collapses.

**Learning-rate selection** (`results/lr_sweep.json`). Selection used the epoch-2 start and the final value of the
256-prompt validation metric; no test tier was used.

| method | lr → final validation-subset reward |
|---|---|
| DPO (β = 0.1) | $2\times10^{-4}$ → 0.246, $5\times10^{-5}$ → 0.672, **$2\times10^{-5}$ → 0.781** |
| PPO | $10^{-4}$ → 0.848, **$3\times10^{-4}$ → 0.863** |
| GRPO | $10^{-4}$ → 0.941, **$3\times10^{-4}$ → 0.953** |

The best DPO setting is the one that moves the policy least.

## 10. Final evaluation (greedy, run once at the end)

Exact-match on each tier. The unsafe rate is 0.000 for every model on every tier, and the mean verifier reward
therefore equals exact-match.

| model | val | `test_comb` | `test_slot` | `test_temp` |
|---|---|---|---|---|
| SFT, epoch 2 (start) | 0.806 | 0.825 | 0.094 | 0.000 |
| DPO β = 0.05 / 0.1 / 0.5 | 0.817 / 0.814 / 0.821 | 0.821 / 0.822 / 0.826 | 0.099 / 0.099 / 0.097 | 0.000 |
| PPO | 0.889 | 0.902 | 0.121 | 0.000 |
| GRPO (verifier) | **0.953** | **0.957** | 0.124 | 0.000 |
| GRPO (learned RM) | 0.440 | 0.469 | 0.056 | 0.000 |

**Per template** (`results.json → final_eval → <model> → val → per_template_em`).
- GRPO fixes T1, T2 and T5–T8, which all go to 1.000, and improves T10 (`wc -l`) from 0.13 to 0.69.
- T4 (`grep -m`, 0.17 → 0.32) and T12 (1 prompt) stay hard.

**The qualitative picture holds.**
- `test_comb` stays near the val ceiling.
- `test_slot` is low at 0.09–0.12: copying unseen names is hard for a model that only ever had to reproduce a
  closed vocabulary.
- `test_temp` is 0: the model never saw `sort | head` or `find`.
- RL on training prompts barely moves either test tier.

## 11. Sanity checks

| check | expected | measured |
|---|---|---|
| SFT loss at epoch 1, batch 1 | ≈ 5.545 ($\ln 256$) | 5.5452 |
| RM loss at epoch 1, batch 1 | ≈ 0.693 ($\ln 2$) | 0.693147 |
| adapters-off logits vs SFT logits | ≈ 0 | 0.0 |
| DPO loss at step 0 | 0.6931 exactly | 0.6931471825 (float32 $\ln 2$) |
| GAE $\hat A_{40}$ | 0.5415, deviation ≈ 0 | 0.5414869555, $1.1\times10^{-16}$ |
| PPO clipped fraction, inner epoch 1 | ≈ 0 | 0.000 |
| leakage assertions | pass | 22 / 22 pass |
| no sequence over 128 bytes | pass | max 108 |
| no shell or interpreter call on any string | none | 0 matches (19 source files + 12 notebook cells) |

The static audit (`clirl/safety_audit.py`) scans every source file and every notebook cell. It looks for
`subprocess`, `os.system`, `os.popen`, `os.exec*`, bare `eval(`/`exec(`, `shell=True`, `pty`, `!` shell escapes and
`%%bash`. Method calls such as `model.eval()` are excluded by the pattern.

## 12. Design decisions and deviations

1. **Starting policy.** Fully trained SFT saturates validation (exact-match 1.000), which leaves RL no signal, so
   every alignment method adapts the epoch-2 SFT checkpoint (0.806). The fully trained network initialises the
   reward model.
2. **Validation size.** Validation has 721 prompts, not 1,000, because the hash split leaves only 721 tuples in the
   val pool. The whole pool is used.
3. **Learning rates.** Each method's learning rate was chosen on the 256-prompt validation subset (§9). Validation
   numbers are therefore slightly optimistic; the test tiers were never used for any choice.
4. **M1 on flagless commands.** For `cp` and `mv`, M1 inserts a garbled flag such as `cp -q …`. This lets all four
   operators apply to every template, so evaluation pairs cover every prompt with every operator and training
   needed 0 fallbacks.
5. **Unsafe patterns.** The list extends the required minimum with `rm -fr` and `>/dev/sd`.
6. **Value head.** It reads stop-gradient hidden states, so the value loss cannot move the policy's adapters, and it
   trains with the LoRA weights in one optimizer.
7. **Advantage whitening.** PPO advantages are whitened per rollout batch for the loss. Reported advantages are raw
   GAE values.
8. **GAE sum.** GAE sums from $l=0$, $\hat A_t=\sum_{l\ge0}(\gamma\lambda)^l\delta_{t+l}$, which matches the closed
   form $(\gamma\lambda)^{50-t}$.
9. **"First validation prompt" quantities.** They are measured with the *final* policy, on one $T=1$ trajectory
   drawn from a generator seeded to 2026.
10. **Exactness choices.** The LM head is zero-initialised, which makes the SFT step-0 loss exactly $\ln 256$.
    Explicit attention is used everywhere, for determinism.
11. **Single seed.** Differences of about 1 point, such as among the DPO β values or in `test_slot`, are within
    seed noise and should not be read as rankings.
