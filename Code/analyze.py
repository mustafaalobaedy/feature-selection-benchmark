"""Analysis of the feature-selection benchmark -> Results/tables, Results/figures, Results/summary.json.

RQ1 accuracy ranks (Friedman + Nemenyi CD, Wilcoxon-Holm), RQ2 runtime, RQ3 stability (Nogueira et al. 2018),
RQ4 compactness + accuracy-vs-k curves, RQ5 data characteristics, RQ6 classifier dependence, synthetic recovery.
Usage: python analyze.py   (FS_RAW=<dir> to analyse another raw folder)
Author: Mustafa Muwafak Alobaedy
"""
import os, sys, glob, json, pickle, warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
ROOT = os.path.dirname(HERE)
RAW = os.environ.get("FS_RAW", os.path.join(ROOT, "Results", "raw"))
OUT = os.environ.get("FS_OUT", os.path.join(ROOT, "Results"))
TAB, FIG = os.path.join(OUT, "tables"), os.path.join(OUT, "figures")
os.makedirs(TAB, exist_ok=True); os.makedirs(FIG, exist_ok=True)
warnings.filterwarnings("ignore")

from datasets import REGISTRY, load
from fs_methods import FAMILY

FAM_ORDER = ["Baseline", "Filter", "Embedded", "Wrapper", "Metaheuristic"]
FAM_COL = {"Baseline": "#7f7f7f", "Filter": "#0072B2", "Embedded": "#009E73",
           "Wrapper": "#E69F00", "Metaheuristic": "#CC79A7"}
GRP_ORDER = ["low", "medium", "high", "synthetic"]
GRP_COL = {"low": "#56B4E9", "medium": "#E69F00", "high": "#D55E00", "synthetic": "#009E73"}
CLFS = ["kNN", "LR", "SVM", "RF", "LGBM"]
# Figures are drawn at their PRINTED size (IDA/SAGE A4: text width 174 mm = 6.85 in, column 3.34 in) so that the
# font sizes below are the sizes on paper (>= 7 pt).
TEXTW, COLW = 6.85, 3.34
plt.rcParams.update({"font.size": 8, "text.color": "#111111", "axes.labelcolor": "#111111",
                     "xtick.color": "#111111", "ytick.color": "#111111", "axes.edgecolor": "#333333",
                     "font.family": "DejaVu Sans", "savefig.dpi": 300, "savefig.bbox": "tight"})


def save(fig, name):
    fig.savefig(os.path.join(FIG, name + ".png")); fig.savefig(os.path.join(FIG, name + ".pdf"))
    plt.close(fig)


def md(df, name, floatfmt=".3f"):
    df.to_csv(os.path.join(TAB, name + ".csv"))
    def fmt(v):
        if isinstance(v, (float, np.floating)):
            return "" if np.isnan(v) else format(v, floatfmt)
        return str(v)
    cols = [str(df.index.name or "")] + [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for i, row in df.iterrows():
        lines.append("| " + " | ".join([str(i)] + [fmt(v) for v in row.values]) + " |")
    with open(os.path.join(TAB, name + ".md"), "w") as f:
        f.write("\n".join(lines) + "\n")


# ------------------------------------------------------------------ load
def load_raw():
    rows, subsets, curves = [], {}, []
    for f in glob.glob(os.path.join(RAW, "*", "*.pkl")):
        r = pickle.load(open(f, "rb"))
        if r.get("status") != "ok":
            continue
        ds, m, rep, fold = r["dataset"], r["method"], r["rep"], r["fold"]
        fid = rep * 5 + fold
        if "subset" in r:
            subsets[(ds, m, fid)] = r["subset"]
        else:
            subsets[(ds, m, fid)] = r["ranking"]
            for c in CLFS:
                for k, v in r["curve"][c].items():
                    curves.append(dict(dataset=ds, method=m, fold=fid, clf=c, k=k, frac=k / r["p"], ba=v[0]))
        for c in CLFS:
            ba, f1, mcc = r["test"][c]
            nsel = len(r["subset"]) if "subset" in r else r["kstar"][c]
            rows.append(dict(dataset=ds, method=m, fold=fid, clf=c, ba=ba, f1=f1, mcc=mcc, nsel=nsel,
                             p=r["p"], sel_wall=r["sel_wall"], sel_cpu=r["sel_cpu"],
                             ranker="subset" not in r))
    df = pd.DataFrame(rows)
    df["family"] = df.method.map(FAMILY)
    df["group"] = df.dataset.map(lambda d: REGISTRY[d][2])
    return df, subsets, pd.DataFrame(curves)


# ------------------------------------------------------------------ statistics helpers
def cd_value(k, n, alpha=0.05):
    q = stats.studentized_range.ppf(1 - alpha, k, np.inf) / np.sqrt(2)
    return q * np.sqrt(k * (k + 1) / (6.0 * n))


def holm(pvals):
    p = np.asarray(pvals, float); order = np.argsort(p); m = len(p)
    adj = np.empty(m); run = 0
    for i, j in enumerate(order):
        run = max(run, (m - i) * p[j]); adj[j] = min(1, run)
    return adj


def nogueira(masks):
    """Nogueira, Sechidis & Brown (2018) stability for M subsets over p features."""
    Z = np.asarray(masks, float); M, p = Z.shape
    if M < 2:
        return np.nan
    kbar = Z.sum(1).mean()
    if kbar in (0, p):
        return np.nan
    s2 = M / (M - 1) * Z.mean(0) * (1 - Z.mean(0))
    return 1 - s2.mean() / ((kbar / p) * (1 - kbar / p))


def cd_diagram(avg_ranks, n, name, title):
    """Critical-difference diagram (Demsar 2006), methods coloured by family."""
    k = len(avg_ranks); cd = cd_value(k, n)
    s = avg_ranks.sort_values()
    lo, hi = 1, k
    fig, ax = plt.subplots(figsize=(TEXTW - 0.57, 0.28 * k / 2 + 2.6))   # labels outside the axes add ~0.57 in
    ax.set_xlim(lo - 0.5, hi + 0.5); ax.set_ylim(0, 1); ax.axis("off")
    y0 = 0.86
    ax.hlines(y0, lo, hi, color="#222222", lw=1)
    for r in range(lo, hi + 1):
        ax.vlines(r, y0, y0 + 0.03, color="#222222", lw=1)
        ax.text(r, y0 + 0.05, str(r), ha="center", va="bottom", fontsize=8)
    ax.hlines(1.02, lo, lo + cd, color="#B00000", lw=2, clip_on=False)
    ax.text(lo + cd + 0.15, 1.02, f"CD = {cd:.2f}", ha="left", va="center", fontsize=8, color="#B00000",
            clip_on=False)
    # cliques: maximal groups of methods not significantly different (each drawn on its OWN row,
    # so that overlapping groups are never merged into one misleading bar)
    vals = s.values; cl = []
    for i in range(k):
        j = np.max(np.where(vals - vals[i] < cd)[0])
        if j > i and not any(a <= i and j <= b for a, b in cl):
            cl.append((i, j))
    bar_dy = 0.022
    for c, (i, j) in enumerate(cl):
        yy = y0 - 0.03 - bar_dy * c
        ax.hlines(yy, vals[i] - 0.03, vals[j] + 0.03, color="#111111", lw=2.2)
    y_lab = y0 - 0.03 - bar_dy * max(len(cl) - 1, 0) - 0.045   # first label row below the last bar
    half = (k + 1) // 2
    step = (y_lab - 0.08) / max(half - 1, 1)
    for i, (m, r) in enumerate(s.items()):
        col = FAM_COL[FAMILY[m]]
        if i < half:
            y = y_lab - i * step; xt = lo - 0.4; ha = "right"
        else:
            y = y_lab - (k - 1 - i) * step; xt = hi + 0.4; ha = "left"
        ax.vlines(r, y, y0, color=col, lw=1)
        ax.hlines(y, min(r, xt), max(r, xt), color=col, lw=1)
        ax.text(xt + (-0.05 if ha == "right" else 0.05), y, f"{m} ({r:.2f})", ha=ha, va="center",
                fontsize=8, color="#111111")
    handles = [plt.Line2D([0], [0], color=FAM_COL[f], lw=3) for f in FAM_ORDER]
    ax.legend(handles, FAM_ORDER, loc="lower center", ncol=5, frameon=False, fontsize=8,
              bbox_to_anchor=(0.5, -0.08))
    ax.set_title(title, fontsize=9, pad=18)
    save(fig, name)
    return cd


# ------------------------------------------------------------------ main analysis
from matplotlib.colors import LinearSegmentedColormap
# light colour-blind-safe scale (good rank = blue, poor rank = pale yellow) so cell text can stay dark
FAM_TXT = {"Baseline": "#3d3d3d", "Filter": "#00507d", "Embedded": "#00664a", "Wrapper": "#8a4f00", "Metaheuristic": "#8c2f6b"}
LIGHT_CMAP = LinearSegmentedColormap.from_list("light", plt.get_cmap("YlGnBu")(np.linspace(0.62, 0.04, 256)))

def txtcol(im, v):
    """Black or white text, whichever contrasts more with the heat-map cell colour."""
    r, g, b, _ = im.cmap(im.norm(v))
    return "#111111"

def place_labels(ax, labels, xs, ys, fs=7):
    """Non-overlapping text labels with leader lines (greedy search over candidate offsets in pixels)."""
    fig = ax.figure; fig.canvas.draw(); r = fig.canvas.get_renderer()
    pts = ax.transData.transform(np.c_[xs, ys])
    taken = [(px - 5, py - 5, px + 5, py + 5) for px, py in pts]   # marker boxes
    order = np.argsort(pts[:, 0])
    cands = [(dx, dy) for rad in (8, 16, 26, 38, 52) for dx, dy in
             [(rad, rad * .4), (rad, -rad), (-rad, rad * .4), (-rad, -rad), (0, rad), (0, -rad * 1.4), (rad, 0), (-rad, 0)]]
    def ov(a, b):
        return not (a[2] < b[0] or b[2] < a[0] or a[3] < b[1] or b[3] < a[1])
    axb = ax.get_window_extent()
    for i in order:
        t = ax.text(0, 0, labels[i], fontsize=fs); bb = t.get_window_extent(r); t.remove()
        w, h = bb.width + 2, bb.height + 1
        px, py = pts[i]
        for dx, dy in cands:
            x0 = px + dx if dx >= 0 else px + dx - w
            if dx == 0: x0 = px - w / 2
            y0 = py + dy - h / 2
            box = (x0, y0, x0 + w, y0 + h)
            inside = box[0] > axb.x0 and box[2] < axb.x1 and box[1] > axb.y0 and box[3] < axb.y1
            if inside and not any(ov(box, o) for o in taken):
                break
        taken.append(box)
        tx, ty = ax.transData.inverted().transform((box[0] + 1, box[1] + h / 2))
        ax.annotate(labels[i], (xs[i], ys[i]), xytext=(tx, ty), textcoords="data", fontsize=fs, va="center",
                    ha="left", color="#111111",
                    arrowprops=dict(arrowstyle="-", color="#666666", lw=0.5, shrinkA=1, shrinkB=4))   # leader to every point


def main():
    df, subsets, curves = load_raw()
    summary = {"n_rows": len(df), "datasets": int(df.dataset.nunique()), "methods": int(df.method.nunique())}
    methods_all = sorted(df.method.unique(), key=lambda m: (FAM_ORDER.index(FAMILY[m]), m))
    # SFS only for p <= 100 -> excluded from the complete-block ranking
    complete = [m for m in methods_all if m != "SFS"]

    # dataset-level score = mean over folds and classifiers
    ds_score = df.groupby(["dataset", "method"])[["ba", "f1", "mcc"]].mean().reset_index()
    piv = ds_score.pivot(index="dataset", columns="method", values="ba")
    piv_c = piv[complete].dropna()
    ranks = piv_c.rank(axis=1, ascending=False)
    avg_rank = ranks.mean().sort_values()
    N = len(piv_c)
    summary["n_complete_datasets"] = N
    if N >= 2:
        fr = stats.friedmanchisquare(*[piv_c[m].values for m in complete])
        summary["friedman_ba"] = dict(chi2=float(fr.statistic), p=float(fr.pvalue), k=len(complete), N=N)
        cd = cd_diagram(avg_rank, N, "fig_cd_overall", f"Mean rank by balanced accuracy ({N} datasets, 5 classifiers)")
        summary["cd_overall"] = float(cd)

    # main table
    T = pd.DataFrame({
        "Family": [FAMILY[m] for m in methods_all],
        "BA": [ds_score[ds_score.method == m].ba.mean() for m in methods_all],
        "Macro-F1": [ds_score[ds_score.method == m].f1.mean() for m in methods_all],
        "MCC": [ds_score[ds_score.method == m].mcc.mean() for m in methods_all],
        "Mean rank (BA)": [avg_rank.get(m, np.nan) for m in methods_all],
        "Feature fraction": [(df[df.method == m].nsel / df[df.method == m].p).median() for m in methods_all],
        "Median sel. time (s)": [df[df.method == m].drop_duplicates(["dataset", "fold"]).sel_wall.median()
                                 for m in methods_all],
    }, index=methods_all)
    for metric in ["f1", "mcc"]:
        pv = ds_score.pivot(index="dataset", columns="method", values=metric)[complete].dropna()
        T[f"Mean rank ({'F1' if metric == 'f1' else 'MCC'})"] = pv.rank(axis=1, ascending=False).mean()
    # Wilcoxon-Holm: every method vs All features and vs the top-ranked method
    best = avg_rank.index[0]
    pa, pb = [], []
    for m in methods_all:
        a = piv[[m, "All"]].dropna(); b = piv[[m, best]].dropna()
        pa.append(stats.wilcoxon(a[m], a["All"]).pvalue if m != "All" and len(a) > 5 and (a[m] != a["All"]).any() else np.nan)
        pb.append(stats.wilcoxon(b[m], b[best]).pvalue if m != best and len(b) > 5 and (b[m] != b[best]).any() else np.nan)
    for col, pv in (("p vs All (Holm)", pa), (f"p vs {best} (Holm)", pb)):
        pv = np.array(pv); ok = ~np.isnan(pv); adj = np.full_like(pv, np.nan); adj[ok] = holm(pv[ok])
        T[col] = adj
    T["Wins vs All"] = [int((piv[m] > piv["All"]).sum()) if m != "All" else np.nan for m in methods_all]
    T = T.sort_values("Mean rank (BA)", na_position="last")
    md(T, "table_main")
    summary["best_method"] = best
    summary["avg_rank_ba"] = avg_rank.round(3).to_dict()

    # per data group ranks
    G = {}
    for g in GRP_ORDER:
        dsg = [d for d in piv_c.index if REGISTRY[d][2] == g]
        if dsg:
            G[g] = piv_c.loc[dsg].rank(axis=1, ascending=False).mean()
    if G:
        Gdf = pd.DataFrame(G)
        Gdf["Family"] = [FAMILY[m] for m in Gdf.index]
        md(Gdf.sort_values(GRP_ORDER[0] if GRP_ORDER[0] in Gdf else Gdf.columns[0]), "table_rank_by_group", ".2f")
        fig, ax = plt.subplots(figsize=(COLW - 0.59, 5.0))
        H = Gdf[[g for g in GRP_ORDER if g in Gdf]].loc[avg_rank.index]
        im = ax.imshow(H.values, cmap=LIGHT_CMAP, aspect="auto")
        ax.set_xticks(range(H.shape[1])); ax.set_xticklabels([c.capitalize() for c in H.columns], fontsize=7.5)
        ax.set_yticks(range(H.shape[0])); ax.set_yticklabels(H.index, fontsize=7.5)
        for lbl in ax.get_yticklabels():
            lbl.set_color(FAM_TXT[FAMILY[lbl.get_text()]])
        for i in range(H.shape[0]):
            for j in range(H.shape[1]):
                v = H.values[i, j]
                ax.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=7.5,
                        color=txtcol(im, v))
        cb = fig.colorbar(im, ax=ax, fraction=0.07, pad=0.03); cb.set_label("Mean rank (lower is better)", fontsize=7.5)
        cb.ax.tick_params(labelsize=7)
        ax.set_title("Mean rank by dataset group", fontsize=8.5)
        save(fig, "fig_rank_by_group")

    # family-level summary: best member per family, per dataset
    fam = ds_score.assign(family=ds_score.method.map(FAMILY))
    fam_best = fam[fam.method != "SFS"].groupby(["dataset", "family"]).ba.max().unstack()
    md(fam_best.rank(axis=1, ascending=False).mean().to_frame("Mean rank of best member"), "table_family_rank", ".2f")

    # RQ6: classifier dependence
    pc = df[df.method.isin(complete)].groupby(["clf", "dataset", "method"]).ba.mean().reset_index()
    CR = {}
    for c in CLFS:
        pvc = pc[pc.clf == c].pivot(index="dataset", columns="method", values="ba").dropna()
        CR[c] = pvc.rank(axis=1, ascending=False).mean()
    CR = pd.DataFrame(CR).loc[avg_rank.index]
    md(CR, "table_rank_by_classifier", ".2f")
    tau = pd.DataFrame(index=CLFS, columns=CLFS, dtype=float)
    for a in CLFS:
        for b in CLFS:
            tau.loc[a, b] = stats.kendalltau(CR[a], CR[b]).statistic
    md(tau, "table_kendall_classifiers", ".2f")
    summary["kendall_tau_classifiers_mean"] = float(tau.values[np.triu_indices(5, 1)].mean())
    fig, ax = plt.subplots(figsize=(COLW - 0.50, 5.0))
    im = ax.imshow(CR.values, cmap=LIGHT_CMAP, aspect="auto")
    ax.set_xticks(range(5)); ax.set_xticklabels(CLFS, fontsize=7.5)
    ax.set_yticks(range(len(CR))); ax.set_yticklabels(CR.index, fontsize=7.5)
    for lbl in ax.get_yticklabels():
        lbl.set_color(FAM_TXT[FAMILY[lbl.get_text()]])
    for i in range(CR.shape[0]):
        for j in range(5):
            v = CR.values[i, j]
            ax.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=7.5,
                    color=txtcol(im, v))
    cb = fig.colorbar(im, ax=ax, fraction=0.07, pad=0.03); cb.set_label("Mean rank (lower is better)", fontsize=7.5)
    cb.ax.tick_params(labelsize=7)
    ax.set_title("Mean rank per downstream classifier", fontsize=8.5)
    save(fig, "fig_rank_by_classifier")

    # RQ3 stability
    st_rows = []
    for (ds, m), grp in pd.Series(subsets).groupby(level=[0, 1]):
        p = int(df[df.dataset == ds].p.iloc[0])
        masks = []
        for idx in grp.values:
            z = np.zeros(p, bool)
            if FAMILY[m] in ("Filter", "Embedded", "Wrapper", "Baseline") and m not in (
                    "All", "L1-LR", "ElasticNet", "SFS", "Boruta"):
                kfix = int(min(max(5, round(0.1 * p)), 50))
                z[idx[:kfix]] = True
            else:
                z[idx] = True
            masks.append(z)
        st_rows.append(dict(dataset=ds, method=m, stability=nogueira(masks)))
    ST = pd.DataFrame(st_rows)
    if len(ST):
        S = ST.groupby("method").stability.mean().reindex(methods_all).to_frame("Mean stability")
        S["Family"] = [FAMILY[m] for m in S.index]
        md(S.sort_values("Mean stability", ascending=False), "table_stability")
        T2 = T.join(S["Mean stability"])
        T2.to_csv(os.path.join(TAB, "table_main_with_stability.csv"))
        summary["stability"] = S["Mean stability"].round(3).to_dict()

    # RQ2 accuracy vs cost (Pareto)
    cost = df.drop_duplicates(["dataset", "method", "fold"]).groupby("method").sel_wall.median()
    fig, ax = plt.subplots(figsize=(TEXTW, 3.7))
    xs = np.array([cost[m] + 1e-3 for m in complete]); ys = np.array([avg_rank[m] for m in complete])
    for m, x0, y0 in zip(complete, xs, ys):
        ax.scatter(x0, y0, s=40, color=FAM_COL[FAMILY[m]], edgecolor="#222222", lw=0.5, zorder=3)
    ax.set_xscale("log"); ax.set_xlim(xs.min() / 2.5, xs.max() * 4); ax.set_ylim(ys.max() + 0.8, ys.min() - 0.8)
    place_labels(ax, list(complete), xs, ys, fs=8)
    ax.set_xlabel("Median selection time per fold (s, log scale)"); ax.set_ylabel("Mean rank (BA, lower is better)")
    handles = [plt.Line2D([0], [0], marker="o", ls="", color=FAM_COL[f], mec="#222222") for f in FAM_ORDER]
    fig.legend(handles, FAM_ORDER, fontsize=8, frameon=False, loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.02))
    ax.grid(alpha=0.3); ax.set_title("Accuracy-cost trade-off")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    save(fig, "fig_pareto")

    # RQ4 accuracy vs k curves (rankers), per group, relative to All
    if len(curves):
        allba = df[df.method == "All"].groupby(["dataset", "fold", "clf"]).ba.mean()
        cv = curves.copy()
        cv["rel"] = cv.ba - allba.reindex(pd.MultiIndex.from_frame(cv[["dataset", "fold", "clf"]])).values
        bins = [0, 0.02, 0.05, 0.1, 0.25, 0.5, 1.0]
        cv["fbin"] = pd.cut(cv.frac, bins, labels=["≤2%", "2–5%", "5–10%", "10–25%", "25–50%", ">50%"])
        groups = [g for g in GRP_ORDER if g in set(cv.dataset.map(lambda d: REGISTRY[d][2]))]
        markers = ["o", "s", "^", "v", "D", "P", "X", "<", ">", "*", "h"]
        mlist = sorted(cv.method.unique(), key=lambda m: (FAM_ORDER.index(FAMILY[m]), m))
        fig, axes = plt.subplots(2, 2, figsize=(TEXTW, 5.6), sharey=True, sharex=True, squeeze=False)
        styles = ["-", (0, (5, 1.5)), (0, (1, 1)), (0, (4, 1, 1, 1)), (0, (8, 2)), (0, (2, 1, 2, 3))]
        fam_i = {}
        for m in mlist:
            fam_i[m] = sum(FAMILY[x] == FAMILY[m] for x in mlist[:mlist.index(m)])
        for ax, g in zip(axes.ravel(), groups):
            sub = cv[cv.dataset.map(lambda d: REGISTRY[d][2]) == g]
            for i, m in enumerate(mlist):
                s = sub[sub.method == m].groupby("fbin", observed=False).rel.mean()
                ls = (0, (3, 2)) if m == "Random" else styles[fam_i[m] % len(styles)]
                ax.plot(range(len(s)), s.values, linestyle=ls, marker=markers[i % len(markers)], ms=4.5, lw=1.2,
                        color=FAM_COL[FAMILY[m]], label=m, mec="#222222", mew=0.4)
            ax.axhline(0, color="#222222", lw=0.8)
            ax.set_xticks(range(len(s))); ax.set_xticklabels(s.index.astype(str), fontsize=8)
            ax.set_title(f"{g.capitalize()}-dimensional" if g != "synthetic" else "Synthetic", fontsize=9)
            ax.grid(alpha=0.3)
        for ax in axes[1]:
            ax.set_xlabel("Fraction of features kept")
        for ax in axes[:, 0]:
            ax.set_ylabel("BA minus BA with all features")
        h, l = axes[0][0].get_legend_handles_labels()
        fig.tight_layout(rect=(0, 0.11, 1, 1))
        fig.legend(h, l, loc="lower center", ncol=6, fontsize=8, frameon=False, handlelength=3.2,
                   bbox_to_anchor=(0.5, 0.0))
        save(fig, "fig_curves")

    # synthetic recovery
    rec = []
    for ds in [d for d in REGISTRY if REGISTRY[d][2] == "synthetic"]:
        _, _, rel, _ = load(ds)
        for (d2, m, fid), idx in subsets.items():
            if d2 != ds:
                continue
            ranker = m not in ("All", "L1-LR", "ElasticNet", "SFS", "Boruta") and FAMILY[m] != "Metaheuristic"
            sel = idx[:len(rel)] if ranker else idx
            tp = np.isin(sel, rel).sum()
            prec = tp / max(len(sel), 1); recl = tp / len(rel)
            rec.append(dict(dataset=ds, method=m, precision=prec, recall=recl,
                            f1=0 if tp == 0 else 2 * prec * recl / (prec + recl)))
    if rec:
        R = pd.DataFrame(rec).groupby(["method", "dataset"]).f1.mean().unstack()
        R["Mean"] = R.mean(1)
        md(R.sort_values("Mean", ascending=False), "table_synthetic_recovery")
        summary["synthetic_f1"] = R["Mean"].round(3).to_dict()

    # RQ5 meta-features and where each family wins
    meta = []
    for ds in piv.index:
        X, y, _, g = load(ds)
        n, p = X.shape
        cnt = np.bincount(y)
        rng = np.random.RandomState(0)
        cols = rng.choice(p, size=min(p, 300), replace=False)
        C = np.corrcoef(X[:, cols], rowvar=False)
        red = np.nanmean(np.abs(C[np.triu_indices(len(cols), 1)]))
        F, pv = stats.f_oneway(*[X[y == c] for c in np.unique(y)]) if p else (None, None)
        pv = np.nan_to_num(pv, nan=1.0)
        q = np.sort(pv) * p / np.arange(1, p + 1)
        relevant_frac = (q <= 0.05).sum() / p
        meta.append(dict(dataset=ds, group=g, n=n, p=p, classes=len(cnt), IR=cnt.max() / cnt.min(),
                         log_p_over_n=np.log10(p / n), redundancy=red, relevant_frac=relevant_frac))
    META = pd.DataFrame(meta).set_index("dataset")
    md(META, "table_datasets")
    gain = fam_best.sub(piv["All"], axis=0)
    corr = {}
    for f in gain.columns:
        corr[f] = {mf: stats.spearmanr(META.loc[gain.index, mf], gain[f], nan_policy="omit").statistic
                   for mf in ["log_p_over_n", "redundancy", "relevant_frac", "IR", "classes"]}
    md(pd.DataFrame(corr).T, "table_metafeature_correlation", ".2f")
    fig, ax = plt.subplots(figsize=(COLW, 3.0))
    for f in [c for c in FAM_ORDER if c in gain.columns and c != "Baseline"]:
        x = META.loc[gain.index, "log_p_over_n"]; yv = gain[f]
        ax.scatter(x, yv, s=14, color=FAM_COL[f], edgecolor="#222222", lw=0.3, label=f, alpha=0.9)
        if len(x) > 3:
            b = np.polyfit(x, yv, 1); xx = np.linspace(x.min(), x.max(), 50)
            ax.plot(xx, np.polyval(b, xx), color=FAM_COL[f], lw=1.2)
    ax.axhline(0, color="#222222", lw=0.8)
    ax.set_xlabel("log10(p / n)"); ax.set_ylabel("BA gain over all features")
    ax.legend(fontsize=7, frameon=False, handletextpad=0.2, borderaxespad=0.2)
    ax.grid(alpha=0.3); ax.set_title("Gain of best family member vs dimensionality", fontsize=8)
    save(fig, "fig_gain_vs_dim")

    # per-dataset BA table (appendix)
    md(piv[methods_all].round(3), "table_ba_per_dataset")
    with open(os.path.join(OUT, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2, default=float)
    print(json.dumps(summary, indent=1, default=float)[:3000])


if __name__ == "__main__":
    main()
