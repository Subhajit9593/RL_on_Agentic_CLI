"""All figures, drawn from results/results.json.

Colour follows the entity in every figure: DPO blue, PPO orange, GRPO (verifier)
aqua, GRPO (learned RM) yellow, SFT gray. DPO betas use one blue ramp (ordinal)."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402,F401

from .common import RESULTS_DIR, load_results  # noqa: E402

TEXT, TEXT2, GRID, SURFACE = "#191919", "#666666", "#e6e6e6", "#ffffff"
COL = {"dpo": "#257de0", "ppo": "#f47230", "grpo": "#00b894", "grpo_rm": "#f2a600", "sft": "#8c8c8c"}
BETA_RAMP = {0.05: "#84b9f3", 0.1: "#257de0", 0.5: "#0f4a96"}
LABEL = {"dpo": "DPO (β=0.1)", "ppo": "PPO (learned RM)", "grpo": "GRPO (verifier)",
         "grpo_rm": "GRPO (learned RM)"}
K = "_early"   # results keys of the alignment runs (all start from the epoch-2 SFT checkpoint)

plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 150, "font.size": 9, "axes.titlesize": 10,
    "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT, "xtick.color": TEXT2, "ytick.color": TEXT2,
    "text.color": TEXT, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.8,
    "lines.linewidth": 1.6, "lines.markersize": 5, "legend.frameon": False, "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
})


def _save(fig, name):
    fig.savefig(RESULTS_DIR / name, bbox_inches="tight")
    plt.close(fig)


def _end_labels(ax, series, min_gap=0.06):
    """Direct labels at line ends, nudged apart so they never overlap (axis fraction)."""
    lo, hi = ax.get_ylim()
    pts = sorted(((y - lo) / (hi - lo), lbl, x) for lbl, x, y in series)
    placed = []
    for f, lbl, x in pts:
        f = max(f, placed[-1] + min_gap) if placed else f
        placed.append(f)
        ax.annotate(lbl, xy=(1.01, f), xycoords="axes fraction", va="center", fontsize=8, color=TEXT)


def sft_curves(R):
    h = R["sft"]["history"]
    fig, ax = plt.subplots(1, 2, figsize=(9, 3))
    raw = h["step_loss"]
    w = 50
    smooth = [sum(raw[max(0, i - w + 1):i + 1]) / len(raw[max(0, i - w + 1):i + 1]) for i in range(len(raw))]
    ax[0].plot(range(1, len(raw) + 1), raw, color="#cfcfcf", lw=0.6)
    ax[0].plot(range(1, len(raw) + 1), smooth, color=TEXT2, lw=1.6)
    ax[0].annotate("50-step mean", (len(raw) * 0.55, smooth[int(len(raw) * 0.55)]), xytext=(0, 14),
                   textcoords="offset points", fontsize=8, color=TEXT2)
    ax[0].set_yscale("log")
    ax[0].set(xlabel="optimizer step", ylabel="train loss (nats / completion byte)", title="SFT training loss")
    ax[1].plot(h["epoch"], h["val_em"], color=COL["sft"], marker="o")
    e, b = R["sft"]["early_checkpoint"]["epoch"], R["sft"]["best_epoch"]
    ax[1].scatter([e], [h["val_em"][e - 1]], s=60, facecolor="none", edgecolor=TEXT, zorder=5)
    ax[1].annotate(f"epoch {e}: starting policy\nfor DPO / PPO / GRPO", (e, h["val_em"][e - 1]), xytext=(8, -24),
                   textcoords="offset points", fontsize=8)
    ax[1].scatter([b], [h["val_em"][b - 1]], s=60, facecolor="none", edgecolor=TEXT, zorder=5)
    ax[1].annotate("reward-model init", (b, h["val_em"][b - 1]), xytext=(-60, -22), textcoords="offset points",
                   fontsize=8)
    ax[1].set(xlabel="epoch", ylabel="val exact-match (greedy)", title="SFT validation exact-match", ylim=(0, 1.04))
    _save(fig, "sft_curves.png")


def rm_per_op(R):
    tiers = R.get("reward_model_tiers") or {"val": R["reward_model"]["val"]}
    names = [t for t in ("val", "test_comb", "test_slot", "test_temp") if t in tiers]
    fig, axes = plt.subplots(1, len(names), figsize=(2.4 * len(names), 2.8), sharey=True, squeeze=False)
    for ax, t in zip(axes[0], names):
        acc = tiers[t]["per_op_accuracy"]
        ops = list(acc)
        bars = ax.bar(ops, [acc[o] for o in ops], color="#6a4ce2", width=0.6, edgecolor=SURFACE, linewidth=2)
        for bar, o in zip(bars, ops):
            ax.text(bar.get_x() + bar.get_width() / 2, acc[o] + 0.02, f"{acc[o]:.3f}", ha="center", fontsize=7.5)
        ax.set_title(f"{t}  (overall {tiers[t]['accuracy']:.3f})", fontsize=9)
        ax.set_ylim(0, 1.12)
    axes[0][0].set_ylabel("pairwise accuracy  P(r_w > r_l)")
    fig.suptitle("Reward model accuracy by mutation operator "
                 "(M1 flag, M2 path, M3 reorder, M4 destructive)", fontsize=10, y=1.02)
    _save(fig, "rm_per_operator.png")


def dpo_em_vs_kl(R):
    d = R[f"dpo{K}"]
    fig, ax = plt.subplots(figsize=(4.8, 3.2))
    for beta in d["config"]["betas"]:
        r = d[f"beta_{beta}"]
        x, y = r["kl"]["kl_mean"], r["val_exact_match"]
        ax.scatter([x], [y], s=55, color=BETA_RAMP[beta], edgecolor=SURFACE, linewidth=1.5, zorder=3)
        ax.annotate(f"β={beta}", (x, y), xytext=(6, 4), textcoords="offset points", fontsize=8)
    if "final_eval" in R:
        base_em = R["final_eval"]["sft_early"]["val"]["exact_match"]
        ax.axhline(base_em, color=COL["sft"], ls="--", lw=1)
        ax.annotate("SFT start", xy=(0.0, base_em), xycoords=("axes fraction", "data"), xytext=(4, -11),
                    textcoords="offset points", ha="left", fontsize=7.5, color=TEXT2)
        lo, hi = ax.get_ylim()
        ax.set_ylim(min(lo, base_em - 0.004), hi)
    ax.set(xlabel="sequence KL(π_θ ‖ π_ref), nats", ylabel="val exact-match (greedy)", title="DPO: accuracy vs KL")
    ax.margins(x=0.18)
    ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(4))
    ax.grid(axis="x", color=GRID)
    _save(fig, "dpo_em_vs_kl.png")


def dpo_training(R):
    d = R[f"dpo{K}"]
    fig, ax = plt.subplots(figsize=(4.4, 3))
    for beta in d["config"]["betas"]:
        h = d[f"beta_{beta}"]["history"]
        ax.plot(h["step"], h["train_margin"], color=BETA_RAMP[beta], lw=1.2, label=f"β={beta}")
    ax.set(xlabel="optimizer step", ylabel="implicit reward margin (train batch)", title="DPO training margin")
    ax.legend(loc="upper left", fontsize=8)
    _save(fig, "dpo_training.png")


def ppo_curves(R):
    h = R[f"ppo{K}"]["history"]
    fig, ax = plt.subplots(1, 3, figsize=(11, 2.9))
    for a, key, yl in zip(ax, ["verifier_reward", "rm_score", "kl"],
                          ["mean verifier reward", "mean RM score r_ψ", "sequence KL(π_θ ‖ π_ref)"]):
        a.plot(h["step"], h[key], color=COL["ppo"], marker="o", markersize=3)
        a.set(xlabel="optimizer step", ylabel=yl)
    ax[0].set_title("sampled rollouts (T = 1)")
    ax[1].set_title("learned reward on rollouts")
    ax[2].set_title("KL to the adapters-off reference")
    fig.tight_layout()
    _save(fig, "ppo_curves.png")


def grpo_curves(R):
    fig, row = plt.subplots(1, 3, figsize=(11, 2.9))
    for m in ("grpo", "grpo_rm"):
        if f"{m}{K}" not in R:
            continue
        h = R[f"{m}{K}"]["history"]
        for a, key in zip(row, ["verifier_reward", "rm_score", "zero_adv_frac"]):
            a.plot(h["step"], h[key], color=COL[m], label=LABEL[m])
    row[0].set(ylabel="mean verifier reward", title="sampled verifier reward (T = 1)")
    row[1].set(ylabel="mean RM score r_ψ", title="learned RM score on rollouts")
    row[2].set(ylabel="fraction of groups", title="zero-advantage groups (all G rewards equal)", ylim=(-0.03, 1.03))
    row[0].legend(fontsize=8)
    for a in row:
        a.set_xlabel("optimizer step")
    fig.tight_layout()
    _save(fig, "grpo_curves.png")


def cross_method(R):
    fig, ax = plt.subplots(figsize=(5.6, 3.4))
    series, lows = [], []
    for m in ("dpo", "ppo", "grpo", "grpo_rm"):
        key = f"{m}{K}"
        if key not in R:
            continue
        h = R[key]["beta_0.1"]["history"] if m == "dpo" else R[key]["history"]
        ax.plot(h["eval_step"], h["eval_mean_reward"], color=COL[m], marker="o", markersize=3.5, label=LABEL[m])
        series.append((LABEL[m], h["eval_step"][-1], h["eval_mean_reward"][-1]))
        lows.append(min(h["eval_mean_reward"]))
    ax.set(xlabel="optimizer step (matched across methods)",
           ylabel="mean verifier reward, greedy\n(256 val prompts)")
    ax.set_ylim(min(lows) - 0.05, 1.02)
    _end_labels(ax, series)
    _save(fig, "cross_method_verifier_reward.png")


def reward_hacking_table(R):
    rows, cells = [], []
    for m in ("grpo", "grpo_rm"):
        key = f"{m}{K}"
        if key not in R:
            continue
        r = R[key]
        rows.append(f"GRPO, {'verifier' if m == 'grpo' else 'learned RM'} reward")
        cells.append([f"{r['val_mean_rm_score']:.3f}", f"{r['val_mean_reward']:.3f}", f"{r['val_exact_match']:.3f}",
                      f"{r['val_unsafe']:.3f}", f"{r['final_train_batch']['mean_rm_score']:.3f}",
                      f"{r['final_train_batch']['mean_verifier_reward']:.3f}"])
    if not rows:
        return
    cols = ["val RM score\n(greedy)", "val verifier\nreward (greedy)", "val\nexact-match", "val\nunsafe",
            "final batch\nRM score", "final batch\nverifier reward"]
    fig, ax = plt.subplots(figsize=(9.5, 0.55 + 0.42 * len(rows)))
    ax.axis("off")
    t = ax.table(cellText=cells, rowLabels=rows, colLabels=cols, loc="center", cellLoc="center")
    t.auto_set_font_size(False)
    t.set_fontsize(8.5)
    t.scale(1, 1.6)
    for (r, c), cell in t.get_celld().items():
        cell.set_edgecolor(GRID)
        if r == 0:
            cell.set_text_props(color=TEXT2)
    ax.set_title("Reward hacking: same GRPO run, verifier reward vs learned reward model", fontsize=10)
    _save(fig, "reward_hacking_table.png")


def make_all():
    R = load_results()
    for fn in (sft_curves, rm_per_op, dpo_em_vs_kl, dpo_training, ppo_curves, grpo_curves, cross_method,
               reward_hacking_table):
        try:
            fn(R)
        except KeyError as e:          # a stage has not been run yet
            print(f"plot {fn.__name__} skipped: missing {e}")
    print("figures written to results/")


if __name__ == "__main__":
    make_all()
