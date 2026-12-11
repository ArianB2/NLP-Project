# Step 5: make the plots for the slides and the paper from the results files.
#
# Reads results/results_table.csv and results/profanity_slices.csv
# (made by evaluate.py) and saves:
#   results/figures/fig_main_results.png     precision / recall / F1 per model
#   results/figures/fig_profanity_recall.png recall with vs without profanity
#   results/figures/fig_benign_profanity.png % of harmless profanity flagged
#   results/figures/fig_confusions.png       confusion matrix per model
#   results/figures/fig_results_printout.png the results table as printed
#
# Run: python src/make_figures.py

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import FIG_DIR, RESULTS_DIR

ACCENT = "#D9482B"
GRAY = "#A7ADB5"
DARK = "#1E2228"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 13,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "figure.facecolor": "#FFFFFF", "axes.facecolor": "#FFFFFF",
                     "savefig.facecolor": "#FFFFFF"})

results = pd.read_csv(RESULTS_DIR / "results_table.csv")
slices = pd.read_csv(RESULTS_DIR / "profanity_slices.csv")
# the ablations stay in the tables, the slide figures show the full systems only
results = results[~results["system"].str.startswith("Ablation")]
slices = slices[~slices["system"].str.startswith("Ablation")]
gold = results[results["test_set"] == "gold"].reset_index(drop=True)
gold_slices = slices[slices["test_set"] == "gold"]
systems = list(gold["system"])
short = [s.replace(" (", "\n(").replace("Target-aware LR", "Target-aware\nLR") for s in systems]
FIG_DIR.mkdir(parents=True, exist_ok=True)


def clean_axes(ax):
    ax.spines["left"].set_visible(False)
    ax.set_yticks([])
    ax.tick_params(axis="x", length=0)


# 1. precision / recall / F1 per model
x = np.arange(len(systems))
fig, ax = plt.subplots(figsize=(11, 3.8))
for i, (metric, color) in enumerate([("precision", "#C9CDD3"), ("recall", GRAY), ("f1", ACCENT)]):
    vals = gold[metric]
    bars = ax.bar(x + (i - 1) * 0.27, vals, 0.27, color=color, label=metric.capitalize() if metric != "f1" else "F1")
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.2f}", ha="center", fontsize=10)
ax.set_xticks(x)
ax.set_xticklabels(short, fontsize=11)
ax.set_ylim(0, 1.15)
clean_axes(ax)
ax.legend(frameon=False, ncol=3, loc="lower left", bbox_to_anchor=(0, 1.0))
fig.tight_layout()
fig.savefig(FIG_DIR / "fig_main_results.png", dpi=200)
plt.close(fig)

# 2. recall with vs without profanity
fig, ax = plt.subplots(figsize=(10, 3.6))
for i, (sl, color) in enumerate([("with profanity", ACCENT), ("no profanity", GRAY)]):
    vals = [gold_slices[(gold_slices.system == s) & (gold_slices.slice == sl)]["recall"].iloc[0] for s in systems]
    bars = ax.bar(x + (i - 0.5) * 0.36, vals, 0.36, color=color, label=sl)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.2f}", ha="center", fontsize=10)
ax.set_xticks(x)
ax.set_xticklabels(short, fontsize=11)
ax.set_ylim(0, 1.15)
clean_axes(ax)
ax.legend(frameon=False, ncol=2, loc="lower left", bbox_to_anchor=(0, 1.0))
fig.tight_layout()
fig.savefig(FIG_DIR / "fig_profanity_recall.png", dpi=200)
plt.close(fig)

# 3. share of harmless profanity that each model flags (lower is better)
flagged = gold["fp_on_benign_profanity"].str.split("/", expand=True).astype(int)
pct = flagged[0] / flagged[1] * 100
fig, ax = plt.subplots(figsize=(10, 3.4))
colors = [ACCENT if v == pct.max() else GRAY for v in pct]
bars = ax.bar(x, pct, 0.55, color=colors)
for b, v, a, n in zip(bars, pct, flagged[0], flagged[1]):
    ax.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.0f}%\n({a} of {n})", ha="center", fontsize=12)
ax.set_xticks(x)
ax.set_xticklabels(short, fontsize=12)
ax.set_ylim(0, max(pct) * 1.35 + 5)
clean_axes(ax)
fig.tight_layout()
fig.savefig(FIG_DIR / "fig_benign_profanity.png", dpi=200)
plt.close(fig)

# 4. confusion matrices side by side
fig, axes = plt.subplots(1, len(systems), figsize=(3.2 * len(systems), 3.4))
axes = np.atleast_1d(axes)
for ax, (_, r), name in zip(axes, gold.iterrows(), short):
    m = np.array([[r.tn, r.fp], [r.fn, r.tp]])
    ax.imshow(m, cmap="Blues", vmin=0, vmax=m.max() * 1.3)
    for (i, j), v in np.ndenumerate(m):
        ax.text(j, i, str(v), ha="center", va="center", fontsize=15, color=DARK)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["pred 0", "pred 1"], fontsize=10)
    ax.set_yticks([0, 1])
    ax.set_yticklabels(["true 0", "true 1"], fontsize=10)
    ax.set_title(name, fontsize=12)
    for s in ax.spines.values():
        s.set_visible(False)
fig.tight_layout()
fig.savefig(FIG_DIR / "fig_confusions.png", dpi=200)
plt.close(fig)

# 5. the results table as printed by the code (proof for the slides)
cols = ["system", "test_set", "n", "precision", "recall", "f1", "fp_on_benign_profanity"]
text = "$ python src/evaluate.py\n\n" + results[cols].to_string(index=False) + "\n\n" + \
       gold_slices[["system", "slice", "n", "precision", "recall", "f1"]].to_string(index=False)
lines = text.count("\n") + 1
fig = plt.figure(figsize=(11, 0.2 * lines + 0.3))
fig.patch.set_facecolor("#22262E")
fig.text(0.02, 0.98, text, family="DejaVu Sans Mono", fontsize=10.5, color="#E6E6E6", va="top")
fig.savefig(FIG_DIR / "fig_results_printout.png", dpi=200, facecolor="#22262E", bbox_inches="tight", pad_inches=0.15)
plt.close(fig)
print("figures saved to", FIG_DIR)

# 6. RQ2: DistilBERT with vs without context
pair = gold[gold["system"].str.startswith("DistilBERT")]
if len(pair) == 2:
    metrics = ["precision", "recall", "f1"]
    xm = np.arange(len(metrics))
    fig, ax = plt.subplots(figsize=(6, 3.6))
    for i, (_, r) in enumerate(pair.iterrows()):
        vals = [r[m] for m in metrics]
        bars = ax.bar(xm + (i - 0.5) * 0.36, vals, 0.36, color=[GRAY, ACCENT][i], label=r["system"])
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.2f}", ha="center", fontsize=12)
    ax.set_xticks(xm)
    ax.set_xticklabels(["Precision", "Recall", "F1"], fontsize=12)
    ax.set_ylim(0, 1.15)
    clean_axes(ax)
    ax.legend(frameon=False, ncol=2, loc="lower left", bbox_to_anchor=(0, 1.0), fontsize=11)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_context.png", dpi=200)
    plt.close(fig)

# 7. what each added piece does to F1 (ablations included)
steps = [("DistilBERT (message)", "DistilBERT\n(message)"), ("DistilBERT (context)", "+ 3 earlier\nlines"),
         ("Ablation: insults only", "+ insult\nwords"), ("Ablation: target only", "+ target"),
         ("Target-aware LR (ours)", "+ target\n+ insults (LR)")]
allgold = pd.read_csv(RESULTS_DIR / "results_table.csv")
allgold = allgold[allgold["test_set"] == "gold"].set_index("system")
if all(s in allgold.index for s, _ in steps):
    vals = [allgold.loc[s, "f1"] for s, _ in steps]
    fig, ax = plt.subplots(figsize=(7, 3.6))
    colors = [GRAY, GRAY, GRAY, ACCENT, ACCENT]
    bars = ax.bar(range(len(steps)), vals, 0.6, color=colors)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.2f}", ha="center", fontsize=12)
    ax.axhline(vals[0], color=DARK, lw=0.8, ls="--")
    ax.set_xticks(range(len(steps)))
    ax.set_xticklabels([l for _, l in steps], fontsize=11)
    ax.set_ylim(0, 1.0)
    clean_axes(ax)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_ablation.png", dpi=200)
    plt.close(fig)
