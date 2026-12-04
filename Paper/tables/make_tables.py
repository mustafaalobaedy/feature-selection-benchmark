"""Build LaTeX tables for the manuscript from Results/ CSV files. Author: Mustafa Muwafak Alobaedy"""
import os, pandas as pd, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
R = lambda f: os.path.join(ROOT, "Results", f)
esc = lambda s: str(s).replace("_", r"\_")

def write(name, s):
    open(os.path.join(HERE, name), "w").write(s); print("wrote", name)

# ---- Table 1 datasets
D = pd.read_csv(R("eda/dataset_meta.csv"))
src = {"pmlb": "PMLB", "skf": "sk-feature", "syn": "Synthetic"}
grp = {"low": "Low", "medium": "Medium", "high": "High", "synthetic": "Synthetic"}
rows = []
for _, r in D.iterrows():
    rows.append(f"{r.ID} & {esc(r.dataset)} & {grp[r.group]} & {src[r.source]} & {r.n:,} & {r.p:,} & {r.classes} & "
                f"{r.IR:.2f} & {r.mean_abs_corr:.2f} & {r.relevant_frac_BH:.2f} \\\\")
write("tab_datasets.tex", r"""\begin{table*}
\small\sf\centering
\caption{Datasets used in the benchmark. $n$: rows after stratified subsampling to at most 5{,}000; $p$: features after removing constant columns; $L$: classes; IR: imbalance ratio (largest/smallest class); $|\bar r|$: mean absolute Pearson correlation between features (300 sampled features); Rel.: fraction of features with a significant ANOVA $F$-test (Benjamini--Hochberg, 5\%).}
\label{tab:datasets}
\begin{tabular}{rllrrrrrrr}
\toprule
ID & Dataset & Group & Source & $n$ & $p$ & $L$ & IR & $|\bar r|$ & Rel.\\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table*}
""")

# ---- Table 2 methods
M = [("ANOVA-F", "Filter", "Ranker", "Univariate $F$-statistic", r"\cite{guyon2003}"),
     ("Chi2", "Filter", "Ranker", r"$\chi^2$ on min--max scaled data", r"\cite{li2017feature}"),
     ("MI", "Filter", "Ranker", "$k$NN mutual information estimator", r"\cite{kraskov2004,ross2014}"),
     ("ReliefF", "Filter", "Ranker", "10 neighbors, $\\le$500 sampled instances", r"\cite{kononenko1994,robnik2003}"),
     ("mRMR", "Filter", "Ranker", "$F$-test correlation quotient, Eq.~(\\ref{eq:mrmr})", r"\cite{peng2005,ding2005}"),
     ("L1-LR", "Embedded", "Selector", "Lasso logistic regression, $C$ by inner CV", r"\cite{tibshirani1996}"),
     ("ElasticNet", "Embedded", "Selector", "$\\alpha=0.5$, $C$ by inner CV, Eq.~(\\ref{eq:enet})", r"\cite{zou2005}"),
     ("RF-Imp", "Embedded", "Ranker", "Random forest impurity importance, 100 trees", r"\cite{breiman2001}"),
     ("LGBM-Gain", "Embedded", "Ranker", "LightGBM gain importance, 100 trees", r"\cite{ke2017}"),
     ("Perm-Imp", "Embedded", "Ranker", "RF permutation importance, 30\\% split, 3 repeats", r"\cite{altmann2010}"),
     ("SHAP", "Embedded", "Ranker", "Mean $|$TreeSHAP$|$ of LightGBM", r"\cite{lundberg2017,lundberg2020}"),
     ("RFE-SVM", "Wrapper", "Ranker", "Linear SVM, 10\\% removed per step", r"\cite{guyon2002}"),
     ("SFS", "Wrapper", "Selector", "Forward search, $k$NN fitness, $p\\le100$ only", r"\cite{whitney1971}"),
     ("Boruta", "Wrapper", "Selector", "50 RF runs, shadow features, Bonferroni", r"\cite{kursa2010}"),
     ("GA", "Metaheuristic", "Selector", "Tournament, uniform crossover, bit-flip", r"\cite{yang1998}"),
     ("PSO", "Metaheuristic", "Selector", "Binary PSO, S-shaped transfer", r"\cite{kennedy1997,mirjalili2013transfer}"),
     ("GWO", "Metaheuristic", "Selector", "Binary grey wolf optimizer", r"\cite{mirjalili2014gwo,emary2016}"),
     ("WOA", "Metaheuristic", "Selector", "Binary whale optimization", r"\cite{mirjalili2016woa,mafarja2018}"),
     ("ACO", "Metaheuristic", "Selector", "Ant colony system, $F$-statistic heuristic", r"\cite{dorigo1997,kashef2015}"),
     ("ACO-GA", "Metaheuristic", "Selector", "Ants plus GA offspring, elite archive", r"\cite{alobaedy2014hybrid}"),
     ("All", "Baseline", "--", "All features", "--"),
     ("Random", "Baseline", "Ranker", "Random permutation of features", "--")]
write("tab_methods.tex", r"""\begin{table*}
\small\sf\centering
\caption{Feature selection methods. Rankers were evaluated with $k^{\ast}$ chosen by inner cross-validation; selectors returned their own subset. All metaheuristics used $N=20$, $T=30$, a shared initial population, and the fitness of Eq.~(\ref{eq:fitness}).}
\label{tab:methods}
\begin{tabular}{lllll}
\toprule
Method & Family & Type & Main settings & Ref.\\
\midrule
""" + "\n".join(" & ".join(m) + r" \\" for m in M) + r"""
\bottomrule
\end{tabular}
\end{table*}
""")

# ---- Table 3 main results
T = pd.read_csv(R("tables/table_main_with_stability.csv"), index_col=0)
def fmt_p(v):
    if pd.isna(v): return "--"
    return "$<$0.001" if v < 0.001 else f"{v:.3f}"
rows = []
for m, r in T.iterrows():
    rk = "--" if pd.isna(r["Mean rank (BA)"]) else f"{r['Mean rank (BA)']:.2f}"
    rkm = "--" if pd.isna(r["Mean rank (MCC)"]) else f"{r['Mean rank (MCC)']:.2f}"
    st = "--" if pd.isna(r["Mean stability"]) else f"{r['Mean stability']:.2f}"
    w = "--" if pd.isna(r["Wins vs All"]) else f"{int(r['Wins vs All'])}"
    name = m + ("$^{a}$" if m == "SFS" else "")
    rows.append(f"{name} & {r.Family} & {r.BA:.3f} & {r['Macro-F1']:.3f} & {r.MCC:.3f} & {rk} & {rkm} & "
                f"{r['Feature fraction']:.2f} & {r['Median sel. time (s)']:.3f} & {st} & {fmt_p(r['p vs All (Holm)'])} & {w} \\\\")
write("tab_main.tex", r"""\begin{table*}
\footnotesize\sf\centering\setlength{\tabcolsep}{4pt}
\caption{Overall results averaged over 34 datasets, 10 outer folds, and 5 classifiers, sorted by mean rank of balanced accuracy (BA; lower rank is better). Frac.: mean fraction of features kept; Time: median selection time per fold in seconds; Stab.: Nogueira stability; $p$ (All): Holm-adjusted Wilcoxon signed-rank $p$-value against using all features; Wins: datasets on which BA exceeded that of All.}
\label{tab:main}
\begin{tabular}{llrrrrrrrrrr}
\toprule
Method & Family & BA & Macro-F1 & MCC & Rank BA & Rank MCC & Frac. & Time (s) & Stab. & $p$ (All) & Wins\\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\multicolumn{12}{l}{$^{a}$SFS was run only on the 17 datasets with $p\le100$ and was excluded from the ranks and the Friedman test.}\\
\end{tabular}
\end{table*}
""")

# ---- Table 4 stability + recovery per synthetic dataset
S = pd.read_csv(R("tables/table_synthetic_recovery.csv"), index_col=0)
rows = []
for m, r in S.iterrows():
    v = lambda c: "--" if pd.isna(r[c]) else f"{r[c]:.2f}"
    rows.append(f"{m} & {v('syn_low')} & {v('syn_multi')} & {v('syn_mid')} & {v('syn_high')} & {v('Mean')} \\\\")
write("tab_recovery.tex", r"""\begin{table}
\footnotesize\sf\centering\setlength{\tabcolsep}{3pt}
\caption{Recovery of the known relevant features on the synthetic datasets ($F_1$ between selected and relevant features, mean of 10 folds). For rankers, the top $|R|$ features were used, where $|R|$ is the number of relevant features.}
\label{tab:recovery}
\begin{tabular}{lrrrrr}
\toprule
Method & syn\_low & syn\_multi & syn\_mid & syn\_high & Mean\\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}
""")

# ---- Table 5 meta-feature correlations
C = pd.read_csv(R("tables/table_metafeature_correlation.csv"), index_col=0)
C = C.loc[["Filter", "Embedded", "Wrapper", "Metaheuristic"]]
rows = [f"{f} & " + " & ".join(f"{v:.2f}" for v in r.values) + r" \\" for f, r in C.iterrows()]
write("tab_meta.tex", r"""\begin{table}
\footnotesize\sf\centering\setlength{\tabcolsep}{3pt}
\caption{Spearman correlation between dataset characteristics and the BA gain of the best member of each family over using all features ($N=34$). With $N=34$, $|\rho|\ge0.34$ corresponds to $p<0.05$.}
\label{tab:meta}
\begin{tabular}{lrrrrr}
\toprule
Family & $\log_{10}(p/n)$ & Redund. & Rel. frac. & IR & Classes\\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}
""")
