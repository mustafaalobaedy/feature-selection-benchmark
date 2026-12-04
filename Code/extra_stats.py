"""Extra numbers quoted in the manuscript text -> Results/tables/extra_stats.txt. Author: Mustafa Muwafak Alobaedy"""
import os, sys, numpy as np, pandas as pd
from scipy import stats
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analyze as A
df, subsets, curves = A.load_raw()
out = []
P = lambda *a: out.append(" ".join(str(x) for x in a))
ds_m = df.groupby(["dataset", "method"]).agg(ba=("ba", "mean"), nsel=("nsel", "mean"), p=("p", "first"),
                                           t=("sel_wall", "median"), group=("group", "first")).reset_index()
ds_m["frac"] = ds_m.nsel / ds_m.p
piv = ds_m.pivot(index="dataset", columns="method", values="ba")
grp = ds_m.groupby("dataset").group.first()
P("== mean BA per group: All vs best method per dataset vs SHAP")
for g in A.GRP_ORDER:
    d = grp[grp == g].index
    best = piv.loc[d].drop(columns=["Random"]).max(1)
    P(g, "All", piv.loc[d, "All"].mean().round(3), "SHAP", piv.loc[d, "SHAP"].mean().round(3),
      "oracle-best", best.mean().round(3), "gain SHAP-All", (piv.loc[d, "SHAP"] - piv.loc[d, "All"]).mean().round(3),
      "#ds SHAP>All+0.01", int(((piv.loc[d, "SHAP"] - piv.loc[d, "All"]) > 0.01).sum()),
      "#ds SHAP<All-0.01", int(((piv.loc[d, "SHAP"] - piv.loc[d, "All"]) < -0.01).sum()))
P("== datasets where best non-random method beats All by >0.01:", int(((piv.drop(columns=["Random"]).max(1) - piv["All"]) > 0.01).sum()), "/", len(piv))
P("== largest gains of best method over All")
gain = (piv.drop(columns=["Random", "All"]).max(1) - piv["All"]).sort_values(ascending=False)
P(gain.head(8).round(3).to_dict())
P("== mean feature fraction by family x group (selectors: subset; rankers: k*)")
ds_m["family"] = ds_m.method.map(A.FAMILY)
P(ds_m.pivot_table(index="method", columns="group", values="frac", aggfunc="mean").round(3).to_string())
P("== mean number of features kept by group")
P(ds_m.pivot_table(index="method", columns="group", values="nsel", aggfunc="mean").round(1).to_string())
P("== median selection time (s) by group")
P(ds_m.pivot_table(index="method", columns="group", values="t", aggfunc="median").round(3).to_string())
P("== total selection CPU-hours per method")
P((df.drop_duplicates(["dataset", "method", "fold"]).groupby("method").sel_wall.sum() / 3600).round(2).sort_values().to_string())
P("== wilcoxon (Holm) SHAP vs others and pairwise among top")
meth = [m for m in piv.columns if m != "SFS"]
for a in ["SHAP", "LGBM-Gain", "RF-Imp", "ElasticNet"]:
    pv = {b: stats.wilcoxon(piv[a], piv[b]).pvalue for b in meth if b != a}
    P(a, {k: round(v, 4) for k, v in pv.items()})
P("== Friedman per group")
for g in A.GRP_ORDER:
    d = grp[grp == g].index
    X = piv.loc[d, meth]
    P(g, stats.friedmanchisquare(*[X[c] for c in meth]))
P("== ACO vs other metaheuristics (Wilcoxon raw p)")
for b in ["GA", "PSO", "GWO", "WOA", "ACO-GA"]:
    P("ACO-GA vs" if False else "ACO vs", b, round(stats.wilcoxon(piv["ACO"], piv[b]).pvalue, 4))
for b in ["GA", "PSO", "GWO", "WOA"]:
    P("ACO-GA vs", b, round(stats.wilcoxon(piv["ACO-GA"], piv[b]).pvalue, 4))
P("== k* distribution for rankers (median k*/p by group)")
r = df[df.ranker & ~df.method.isin(["Random"])]
P((r.assign(f=r.nsel / r.p).groupby("group").f.median()).round(3).to_dict())
P("== Spearman p-values meta-features")
meta = pd.read_csv(os.path.join(A.ROOT, "Results", "tables", "table_datasets.csv"), index_col=0)
fam = ds_m[ds_m.method != "SFS"].groupby(["dataset", "family"]).ba.max().unstack()
g2 = fam.sub(piv["All"], axis=0)
for f in ["Filter", "Embedded", "Wrapper", "Metaheuristic"]:
    P(f, {mf: tuple(np.round(stats.spearmanr(meta.loc[g2.index, mf], g2[f]), 3)) for mf in ["log_p_over_n", "redundancy", "relevant_frac", "IR", "classes"]})
P("== BA of All per classifier, mean")
P(df[df.method == "All"].groupby("clf").ba.mean().round(3).to_dict())
P("== best classifier-method combos per group (mean BA)")
for g in A.GRP_ORDER:
    s = df[df.group == g].groupby(["clf", "method"]).ba.mean().sort_values(ascending=False).head(4).round(3)
    P(g, s.to_dict())
open(os.path.join(A.ROOT, "Results", "tables", "extra_stats.txt"), "w").write("\n".join(out))
print("\n".join(out))
