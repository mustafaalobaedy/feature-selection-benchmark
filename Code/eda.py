"""Exploratory data analysis of the 34 benchmark datasets -> Results/eda/.
Figure: (a) size landscape n vs p, (b) class imbalance, (c) redundancy vs relevance, (d) |correlation| distributions.
Author: Mustafa Muwafak Alobaedy
"""
import os, sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from datasets import REGISTRY, load

OUT = os.path.join(os.path.dirname(HERE), "Results", "eda"); os.makedirs(OUT, exist_ok=True)
GRP_ORDER = ["low", "medium", "high", "synthetic"]
GRP_COL = {"low": "#56B4E9", "medium": "#E69F00", "high": "#D55E00", "synthetic": "#009E73"}
GRP_LBL = {"low": "Low-dim (p<50)", "medium": "Medium-dim (50-1000)", "high": "High-dim (p>1000)", "synthetic": "Synthetic"}
plt.rcParams.update({"font.size": 8.5,   # drawn at printed width (6.85 in) -> sizes are print sizes
                      "text.color": "#111111", "axes.labelcolor": "#111111",
                     "xtick.color": "#111111", "ytick.color": "#111111", "savefig.dpi": 300, "savefig.bbox": "tight"})

rows, corr_samples = [], {}
for i, ds in enumerate(REGISTRY, 1):
    X, y, rel, g = load(ds)
    n, p = X.shape
    cnt = np.bincount(y)
    rng = np.random.RandomState(0)
    cols = rng.choice(p, size=min(p, 300), replace=False)
    C = np.corrcoef(X[:, cols], rowvar=False)
    ac = np.abs(C[np.triu_indices(len(cols), 1)]); ac = ac[~np.isnan(ac)]
    corr_samples[ds] = ac
    _, pv = stats.f_oneway(*[X[y == c] for c in np.unique(y)])
    pv = np.nan_to_num(pv, nan=1.0); srt = np.sort(pv)
    bh = srt <= 0.05 * np.arange(1, p + 1) / p
    relevant_frac = (np.max(np.where(bh)[0]) + 1) / p if bh.any() else 0.0
    rows.append(dict(ID=i, dataset=ds, group=g, source=REGISTRY[ds][0], n=n, p=p, classes=len(cnt),
                     IR=round(cnt.max() / cnt.min(), 2), p_over_n=round(p / n, 3),
                     mean_abs_corr=round(float(ac.mean()), 3), relevant_frac_BH=round(relevant_frac, 3),
                     known_relevant=len(rel)))
D = pd.DataFrame(rows)
D.to_csv(os.path.join(OUT, "dataset_meta.csv"), index=False)
print(D.to_string(index=False))

def repel(ax, xs, ys, logx=False, logy=False, d=0.068, iters=400):
    """Spread overlapping markers apart (axes-fraction units); returns new data coordinates."""
    ax.figure.canvas.draw()
    def to_frac(v, lim, lg):
        v, lim = (np.log10(v), np.log10(lim)) if lg else (np.asarray(v, float), np.asarray(lim, float))
        return (v - lim[0]) / (lim[1] - lim[0])
    def from_frac(f, lim, lg):
        lim = np.log10(lim) if lg else np.asarray(lim, float)
        v = lim[0] + f * (lim[1] - lim[0])
        return 10 ** v if lg else v
    fx, fy = to_frac(xs, ax.get_xlim(), logx), to_frac(ys, ax.get_ylim(), logy)
    P = np.c_[fx, fy].astype(float); P0 = P.copy()
    for _ in range(iters):
        moved = False
        for i in range(len(P)):
            for j in range(i + 1, len(P)):
                v = P[j] - P[i]; dist = np.hypot(*v)
                if dist < d:
                    v = v / dist if dist > 1e-9 else np.array([1.0, 0.0])
                    shift = (d - dist) / 2 * v
                    P[i] -= shift; P[j] += shift; moved = True
        P = np.clip(P, 0.03, 0.97)
        if not moved:
            break
    return from_frac(P[:, 0], ax.get_xlim(), logx), from_frac(P[:, 1], ax.get_ylim(), logy), (P - P0)


def bubbles(ax, D, xcol, ycol, logx=False, logy=False):
    for g in GRP_ORDER:
        s = D[D.group == g]
        ax.scatter(s[xcol], s[ycol], s=8, color=GRP_COL[g], zorder=2)   # true position
    nx, ny, _ = repel(ax, D[xcol].values, D[ycol].values, logx, logy)
    for (_, r), x2, y2 in zip(D.iterrows(), nx, ny):
        ax.plot([r[xcol], x2], [r[ycol], y2], color="#555555", lw=0.5, zorder=2)
        ax.scatter([x2], [y2], s=115, color=GRP_COL[r.group], edgecolor="#222222", lw=0.6, zorder=3)
        ax.text(x2, y2, str(r.ID), ha="center", va="center", fontsize=7, color="#111111", zorder=4)


fig, ax = plt.subplots(2, 2, figsize=(6.85, 8.9), gridspec_kw=dict(height_ratios=[1.3, 1]))
# (a) landscape
a = ax[0, 0]
a.set_xscale("log"); a.set_yscale("log"); a.set_xlim(30, 1.2e4); a.set_ylim(7, 2.5e4)
a.plot([30, 1.2e4], [30, 1.2e4], ls="--", color="#555555", lw=0.8)
a.text(2.5e3, 1.2e3, "p = n", fontsize=8, color="#333333")
bubbles(a, D, "n", "p", True, True)
a.set_xlabel("Samples n (log)"); a.set_ylabel("Features p (log)")
a.set_title("(a) Size landscape (numbers = dataset ID)"); a.grid(alpha=0.3)
# (b) imbalance
b = ax[0, 1]
Ds = D.assign(go=D.group.map(GRP_ORDER.index)).sort_values(["go", "IR"], ascending=[False, True])
b.barh(range(len(Ds)), Ds.IR, color=[GRP_COL[g] for g in Ds.group], edgecolor="#222222", lw=0.4)
b.set_xscale("log"); b.set_yticks(range(len(Ds))); b.set_yticklabels(Ds.dataset, fontsize=7); b.set_ylim(-0.7, len(Ds) - 0.3)
b.set_xlabel("Imbalance ratio (max/min class, log)"); b.set_title("(b) Class imbalance"); b.grid(axis="x", alpha=0.3)
for j, (_, r) in enumerate(Ds.iterrows()):
    b.text(r.IR * 1.08, j, f"L={r.classes}", va="center", fontsize=7, color="#111111")
b.set_xlim(0.9, Ds.IR.max() * 4)
# (c) redundancy vs relevance
c = ax[1, 0]
c.set_xlim(-0.05, 1.05); c.set_ylim(-0.08, 1.08)
bubbles(c, D, "mean_abs_corr", "relevant_frac_BH")
c.set_xlabel("Redundancy: mean |Pearson r| between features"); c.set_ylabel("Relevant-feature fraction (ANOVA, BH 5%)")
c.set_title("(c) Redundancy vs relevance"); c.grid(alpha=0.3)
# (d) correlation distributions by group
d = ax[1, 1]
data = [np.concatenate([corr_samples[x] for x in D[D.group == g].dataset]) for g in GRP_ORDER]
vp = d.violinplot(data, showmedians=True, showextrema=False)
for body, g in zip(vp["bodies"], GRP_ORDER):
    body.set_facecolor(GRP_COL[g]); body.set_edgecolor("#222222"); body.set_alpha(0.85)
vp["cmedians"].set_color("#111111")
d.set_xticks(range(1, 5)); d.set_xticklabels(["Low", "Medium", "High", "Synthetic"])
d.set_ylabel("|Pearson r| between feature pairs"); d.set_title("(d) Feature-correlation distribution"); d.grid(axis="y", alpha=0.3)
handles = [plt.Line2D([0], [0], marker="o", ls="", ms=8, color=GRP_COL[g], mec="#222222") for g in GRP_ORDER]
fig.legend(handles, [GRP_LBL[g] for g in GRP_ORDER], loc="lower center", ncol=4, frameon=False, fontsize=8,
           bbox_to_anchor=(0.5, -0.01))
fig.tight_layout(rect=(0, 0.03, 1, 1))
fig.savefig(os.path.join(OUT, "fig_eda.png")); fig.savefig(os.path.join(OUT, "fig_eda.pdf"))
print("saved", OUT)
