import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = sys.argv[1] if len(sys.argv) > 1 else "."
s = pd.read_csv(f"{OUT}/types_summary.csv")

# same series encoding as the contamination figure: low capacity dashed, high capacity solid
SERIES = [
    ("Logistic regression",      "#2a78d6", "o", "--"),
    ("AdaBoost (stumps)",        "#eb6834", "x", "--"),
    ("Shallow tree (depth 3)",   "#1baf7a", "s", "--"),
    ("Neural network (MLP)",     "#eda100", "^", "-"),
    ("Random forest",            "#e87ba4", "D", "-"),
    ("Deep tree (unlimited)",    "#008300", "v", "-"),
    ("AdaBoost (depth-5 trees)", "#6250d6", "P", "-"),
]
INK, MUTED, GRID, CLEAN = "#0b0b0b", "#52514e", "#e4e3df", "#8a8984"

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.5})
fig, axes = plt.subplots(2, 2, figsize=(11, 8.6), dpi=200, sharey=True)


def style(ax, title, xlabel):
    ax.axhline(0.5, color=MUTED, lw=1, ls=":", zorder=1)
    ax.set_title(title, loc="left", color=INK, fontsize=11, fontweight="bold")
    ax.set_xlabel(xlabel, color=MUTED)
    ax.set_ylim(0.45, 1.02)
    ax.grid(axis="y", color=GRID, lw=0.8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#c3c2b7")
    ax.tick_params(colors=MUTED)


def mk_kw(col, mk):
    return dict(color=col, marker=mk, ms=6, markeredgewidth=0.8,
                markeredgecolor=col if mk == "x" else "white", zorder=3)


def line_panel(ax, exp, xform=float, has_clean=True):
    d = s[s.experiment == exp].copy()
    d["x"] = d.level.map(xform)
    for name, col, mk, ls in SERIES:
        m = d[(d.model == name) & (d.condition == "leaky")].sort_values("x")
        ax.plot(m.x, m.accuracy_mean, lw=2, ls=ls, label=name, **mk_kw(col, mk))
    if has_clean:
        c = d[d.condition == "clean"].groupby("x").accuracy_mean.agg(["min", "max"]).reset_index()
        ax.fill_between(c.x, c["min"], c["max"], color=CLEAN, alpha=0.35, lw=0, zorder=2,
                        label="Clean pipeline (range over all 7 models)")
    return d


# A: feature selection on the full data (L1.3)
ax = axes[0, 0]
line_panel(ax, "feature_selection")
ax.set_xscale("log")
ax.set_xticks([20, 50, 100, 200, 500, 1000, 2000])
ax.set_xticklabels(["20", "50", "100", "200", "500", "1,000", "2,000"])
style(ax, "A. Feature selection on the full data (L1.3)",
      "Candidate features, of which the 20 most associated with the label are kept")

# B: preprocessing on the full data (L1.2), categorical x
ax = axes[0, 1]
d = s[s.experiment == "preprocessing"]
steps = ["Standardization", "Mean imputation", "PCA (10 components)"]
offsets = np.linspace(-0.27, 0.27, len(SERIES))
for (name, col, mk, ls), off in zip(SERIES, offsets):
    m = d[(d.model == name) & (d.condition == "leaky")].set_index("level").loc[steps]
    ax.plot(np.arange(3) + off, m.accuracy_mean, ls="none", **mk_kw(col, mk))
c = d[d.condition == "clean"].groupby("level").accuracy_mean.agg(["min", "max"]).loc[steps]
for i, (lo, hi) in enumerate(zip(c["min"], c["max"])):
    ax.fill_between([i - 0.36, i + 0.36], lo, hi, color=CLEAN, alpha=0.35, lw=0, zorder=2)
ax.set_xticks(range(3))
ax.set_xticklabels(steps)
ax.set_xlim(-0.6, 2.6)
style(ax, "B. Preprocessing fitted on the full data (L1.2)", "Preprocessing step (markers: leaky pipeline)")

# C: repeated subjects (L3.2)
ax = axes[1, 0]
line_panel(ax, "repeated_subjects")
ax.set_xscale("log")
ax.set_xticks([1, 2, 4, 5, 10, 20])
ax.set_xticklabels(["1", "2", "4", "5", "10", "20"])
style(ax, "C. Records of the same subject on both sides (L3.2)",
      "Records per subject (random record split; clean: split by subject)")

# D: a feature that encodes the label (L2)
ax = axes[1, 1]
line_panel(ax, "label_feature", xform=lambda v: float(v) * 100, has_clean=False)
ax.plot([50, 100], [0.5, 1.0], color="#b9b8b2", lw=1, zorder=1)
ax.text(51, 0.95, "thin gray line: accuracy of the\nleaky feature on its own", color=MUTED, fontsize=8.5, ha="left", va="top")
style(ax, "D. A feature that encodes the label (L2)",
      "Rows in which the leaky feature agrees with the label (%)")

for a in axes[:, 0]:
    a.set_ylabel("Test accuracy", color=MUTED)
axes[0, 0].text(2000, 0.47, "dotted: chance (true performance)", color=MUTED, fontsize=8.5, ha="right", va="center")

handles, labels = axes[0, 0].get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, fontsize=9,
           bbox_to_anchor=(0.5, -0.005))
fig.suptitle("Four more leakage types on random data: the true accuracy is 50% in every panel",
             x=0.01, ha="left", color=INK, fontsize=12)
fig.tight_layout(rect=(0, 0.07, 1, 0.97))
fig.savefig(f"{OUT}/leakage_types.png", facecolor="white")
print("saved")
