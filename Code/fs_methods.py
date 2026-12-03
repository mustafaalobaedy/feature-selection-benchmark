"""Feature-selection methods for the benchmark.

Two kinds of method are implemented:
  * rankers  : return a ranking (indices, best first) of at most K_MAX features; the subset size k
               is chosen afterwards (inner CV) or swept (accuracy-vs-k curves).
  * selectors: return their own subset (boolean mask); the method decides the size.
All methods receive standardized training data only (selection is done inside each outer training fold).
Author: Mustafa Muwafak Alobaedy
"""
import numpy as np
from sklearn.feature_selection import f_classif, chi2, mutual_info_classif
from sklearn.preprocessing import MinMaxScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import LinearSVC
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.metrics import balanced_accuracy_score
from sklearn.neighbors import KNeighborsClassifier
import warnings

K_MAX = 200


def _order(scores, kmax=K_MAX):
    s = np.nan_to_num(np.asarray(scores, float), nan=-np.inf)
    return np.argsort(-s, kind="stable")[:kmax]


def safe_cv(y, n_splits, seed):
    """Stratified K-fold with n_splits reduced when the smallest class is tiny."""
    m = np.bincount(y)[np.bincount(y) > 0].min()
    return StratifiedKFold(n_splits=max(2, min(n_splits, m)), shuffle=True, random_state=seed)


# ----------------------------------------------------------------------------- filters
def rank_random(X, y, seed):
    return np.random.RandomState(seed).permutation(X.shape[1])[:K_MAX]


def rank_anova(X, y, seed):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return _order(f_classif(X, y)[0])


def rank_chi2(X, y, seed):
    Xm = MinMaxScaler().fit_transform(X)
    return _order(chi2(Xm, y)[0])


def rank_mi(X, y, seed):
    return _order(mutual_info_classif(X, y, n_neighbors=3, random_state=seed))


def relieff_scores(X, y, seed, n_neighbors=10, m_max=500):
    """ReliefF (Kononenko 1994; Robnik-Sikonja & Kononenko 2003), Manhattan distance on [0,1] data."""
    rng = np.random.RandomState(seed)
    Xm = MinMaxScaler().fit_transform(X)
    n, p = Xm.shape
    classes, counts = np.unique(y, return_counts=True)
    prior = counts / n
    idx = rng.choice(n, size=min(n, m_max), replace=False)
    W = np.zeros(p)
    for i in idx:
        diff = np.abs(Xm - Xm[i])                      # n x p
        d = diff.sum(1)
        d[i] = np.inf
        ci = y[i]
        pi = prior[np.searchsorted(classes, ci)]
        for c, pc in zip(classes, prior):
            members = np.where(y == c)[0]
            members = members[members != i]
            if members.size == 0:
                continue
            kk = min(n_neighbors, members.size)
            near = members[np.argpartition(d[members], kk - 1)[:kk]]
            contrib = diff[near].mean(0)
            if c == ci:
                W -= contrib
            else:
                W += pc / (1 - pi) * contrib
    return W / len(idx)


def rank_relieff(X, y, seed):
    return _order(relieff_scores(X, y, seed))


def rank_mrmr(X, y, seed, kmax=K_MAX):
    """mRMR (Peng et al., 2005), FCQ variant: F-statistic relevance / mean |Pearson| redundancy."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        rel = np.nan_to_num(f_classif(X, y)[0])
    p = X.shape[1]
    kmax = min(kmax, p)
    Z = (X - X.mean(0)) / (X.std(0) + 1e-12)
    n = X.shape[0]
    selected = [int(np.argmax(rel))]
    red_sum = np.zeros(p)
    cand = np.ones(p, bool)
    cand[selected[0]] = False
    for _ in range(kmax - 1):
        last = selected[-1]
        red_sum += np.abs(Z.T @ Z[:, last]) / n
        score = rel / np.maximum(red_sum / len(selected), 1e-6)
        score[~cand] = -np.inf
        j = int(np.argmax(score))
        selected.append(j)
        cand[j] = False
    return np.array(selected)


# ----------------------------------------------------------------------------- embedded
def _rf(seed, n=100):
    return RandomForestClassifier(n_estimators=n, n_jobs=1, random_state=seed)


def rank_rf(X, y, seed):
    return _order(_rf(seed).fit(X, y).feature_importances_)


def _lgbm(seed):
    import lightgbm as lgb
    return lgb.LGBMClassifier(n_estimators=100, learning_rate=0.1, num_leaves=15, min_child_samples=3,
                              subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                              n_jobs=1, random_state=seed, verbose=-1)


def rank_lgbm(X, y, seed):
    m = _lgbm(seed).fit(X, y)
    return _order(m.booster_.feature_importance(importance_type="gain"))


def rank_perm(X, y, seed):
    """Permutation importance (Breiman 2001) of a RF on an inner 30% validation split."""
    from sklearn.inspection import permutation_importance
    strat = y if np.bincount(y)[np.bincount(y) > 0].min() >= 2 else None
    Xa, Xb, ya, yb = train_test_split(X, y, test_size=0.3, stratify=strat, random_state=seed)
    rf = _rf(seed).fit(Xa, ya)
    imp = permutation_importance(rf, Xb, yb, n_repeats=3, random_state=seed, n_jobs=1,
                                 scoring="balanced_accuracy").importances_mean
    # break ties among zero-importance features with impurity importance
    return _order(imp + 1e-9 * rf.feature_importances_)


def rank_shap(X, y, seed):
    """Mean |SHAP| (Lundberg & Lee 2017) of a LightGBM model (TreeSHAP)."""
    import shap
    m = _lgbm(seed).fit(X, y)
    rng = np.random.RandomState(seed)
    rows = rng.choice(len(y), size=min(len(y), 1000), replace=False)
    sv = shap.TreeExplainer(m).shap_values(X[rows])
    sv = np.abs(np.asarray(sv))
    # binary: (n,p); multiclass: (n,p,k) or (k,n,p)
    if sv.ndim == 3:
        axes = tuple(i for i in range(3) if sv.shape[i] != X.shape[1])
        imp = sv.mean(axis=axes)
    else:
        imp = sv.mean(0)
    gain = m.booster_.feature_importance(importance_type="gain")
    return _order(imp + 1e-12 * gain)


# ----------------------------------------------------------------------------- wrapper ranker
def rank_rfe(X, y, seed, step=0.1):
    """Recursive feature elimination (Guyon et al., 2002) with a linear SVM; full elimination order."""
    remaining = np.arange(X.shape[1])
    eliminated = []
    while remaining.size > 1:
        svm = LinearSVC(C=1.0, dual="auto", max_iter=3000, random_state=seed)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            svm.fit(X[:, remaining], y)
        w = np.abs(svm.coef_).sum(0)
        n_drop = max(1, int(step * remaining.size))
        if remaining.size - n_drop < 1:
            n_drop = remaining.size - 1
        drop = np.argsort(w, kind="stable")[:n_drop]          # weakest first
        eliminated.extend(remaining[drop].tolist())
        remaining = np.delete(remaining, drop)
    order = remaining.tolist() + eliminated[::-1]
    return np.array(order[:K_MAX])


RANKERS = {
    "Random": rank_random,
    "ANOVA-F": rank_anova,
    "Chi2": rank_chi2,
    "MI": rank_mi,
    "ReliefF": rank_relieff,
    "mRMR": rank_mrmr,
    "RF-Imp": rank_rf,
    "LGBM-Gain": rank_lgbm,
    "Perm-Imp": rank_perm,
    "SHAP": rank_shap,
    "RFE-SVM": rank_rfe,
}


# ----------------------------------------------------------------------------- selectors
def sel_all(X, y, seed):
    return np.ones(X.shape[1], bool)


def _sparse_lr(X, y, seed, penalty):
    Cs = [0.003, 0.01, 0.03, 0.1, 0.3, 1.0]
    cv = safe_cv(y, 3, seed)

    def make(C):
        if penalty == "l1":
            return LogisticRegression(penalty="l1", C=C, solver="liblinear", max_iter=2000, random_state=seed)
        return LogisticRegression(penalty="elasticnet", l1_ratio=0.5, C=C, solver="saga", tol=1e-3,
                                  max_iter=1000, random_state=seed)

    best, best_C = -1, None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for C in Cs:
            sc = []
            for tr, va in cv.split(X, y):
                m = make(C).fit(X[tr], y[tr])
                sc.append(balanced_accuracy_score(y[va], m.predict(X[va])))
            if np.mean(sc) > best + 1e-9:
                best, best_C = np.mean(sc), C
        for C in [best_C] + [c for c in Cs if c > best_C]:
            mask = np.abs(make(C).fit(X, y).coef_).sum(0) > 1e-10
            if mask.any():
                return mask
    return np.isin(np.arange(X.shape[1]), rank_anova(X, y, seed)[:1])


def sel_l1(X, y, seed):
    return _sparse_lr(X, y, seed, "l1")


def sel_enet(X, y, seed):
    return _sparse_lr(X, y, seed, "enet")


def sel_boruta(X, y, seed, max_iter=50, alpha=0.05):
    """Boruta (Kursa & Rudnicki, 2010): shadow features + binomial test with Bonferroni correction."""
    from scipy.stats import binom
    rng = np.random.RandomState(seed)
    n, p = X.shape
    hits = np.zeros(p)
    active = np.ones(p, bool)                  # not yet rejected
    accepted = np.zeros(p, bool)
    imp_sum = np.zeros(p)
    it = 0
    for it in range(1, max_iter + 1):
        cols = np.where(active & ~accepted)[0]
        cur = np.where(active)[0]
        if cols.size == 0:
            break
        Xs = X[:, cur].copy()
        for j in range(Xs.shape[1]):
            rng.shuffle(Xs[:, j])
        rf = RandomForestClassifier(n_estimators=100, max_depth=7, n_jobs=1,
                                    random_state=rng.randint(1 << 30))
        rf.fit(np.hstack([X[:, cur], Xs]), y)
        imp = rf.feature_importances_
        real, shadow = imp[: cur.size], imp[cur.size:]
        hits[cur] += real > shadow.max()
        imp_sum[cur] += real
        if it >= 5:
            thr = alpha / p
            up = binom.sf(hits - 1, it, 0.5)          # P(H >= hits)
            low = binom.cdf(hits, it, 0.5)            # P(H <= hits)
            accepted |= active & (up < thr)
            active &= ~(low < thr) | accepted
    if not accepted.any():                      # keep tentative features, else best one
        tentative = active & (hits > it / 2)
        accepted = tentative if tentative.any() else np.isin(np.arange(p), [int(np.argmax(imp_sum))])
    return accepted


def knn_fitness_factory(X, y, seed, alpha=0.99, n_cap=2000):
    """Wrapper fitness used by SFS and all metaheuristics:
       f(S) = alpha * (1 - BA_kNN(S)) + (1 - alpha) * |S| / p, 3-fold stratified CV, k = 5."""
    rng = np.random.RandomState(seed)
    if len(y) > n_cap:
        idx, _ = train_test_split(np.arange(len(y)), train_size=n_cap, stratify=y, random_state=seed)
        X, y = X[idx], y[idx]
    p = X.shape[1]
    folds = list(safe_cv(y, 3, seed).split(X, y))
    cache = {}
    counter = {"evals": 0}

    def f(mask):
        mask = np.asarray(mask, bool)
        if not mask.any():
            return 1.0
        key = np.packbits(mask).tobytes()
        if key in cache:
            return cache[key]
        counter["evals"] += 1
        Xs = X[:, mask]
        sc = []
        for tr, va in folds:
            knn = KNeighborsClassifier(n_neighbors=5, algorithm="brute").fit(Xs[tr], y[tr])
            sc.append(balanced_accuracy_score(y[va], knn.predict(Xs[va])))
        val = alpha * (1 - float(np.mean(sc))) + (1 - alpha) * mask.sum() / p
        cache[key] = val
        return val

    f.counter = counter
    f.p = p
    return f


def sel_sfs(X, y, seed, max_p=100):
    """Sequential forward selection (Whitney 1971) with the kNN wrapper fitness; stops when no gain."""
    p = X.shape[1]
    if p > max_p:
        return None                                # not applicable (too costly)
    f = knn_fitness_factory(X, y, seed)
    mask = np.zeros(p, bool)
    best = 1.0
    while not mask.all():
        cand = np.where(~mask)[0]
        vals = []
        for j in cand:
            m = mask.copy(); m[j] = True
            vals.append(f(m))
        j = int(np.argmin(vals))
        if vals[j] < best - 1e-12:
            best = vals[j]
            mask[cand[j]] = True
        else:
            break
    return mask


def _mh(name):
    def run(X, y, seed):
        from metaheuristics import ALGORITHMS
        f = knn_fitness_factory(X, y, seed)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            eta = np.nan_to_num(f_classif(X, y)[0]) if name in ("ACO", "ACO-GA") else None
        mask = ALGORITHMS[name](f, X.shape[1], seed, eta=eta)
        if not mask.any():
            mask[int(np.argmax(np.nan_to_num(f_classif(X, y)[0])))] = True
        return mask
    return run


SELECTORS = {
    "All": sel_all,
    "L1-LR": sel_l1,
    "ElasticNet": sel_enet,
    "SFS": sel_sfs,
    "Boruta": sel_boruta,
    "GA": _mh("GA"),
    "PSO": _mh("PSO"),
    "GWO": _mh("GWO"),
    "WOA": _mh("WOA"),
    "ACO": _mh("ACO"),
    "ACO-GA": _mh("ACO-GA"),
}

FAMILY = {"Random": "Baseline", "All": "Baseline",
          "ANOVA-F": "Filter", "Chi2": "Filter", "MI": "Filter", "ReliefF": "Filter", "mRMR": "Filter",
          "RF-Imp": "Embedded", "LGBM-Gain": "Embedded", "Perm-Imp": "Embedded", "SHAP": "Embedded",
          "L1-LR": "Embedded", "ElasticNet": "Embedded",
          "RFE-SVM": "Wrapper", "SFS": "Wrapper", "Boruta": "Wrapper",
          "GA": "Metaheuristic", "PSO": "Metaheuristic", "GWO": "Metaheuristic", "WOA": "Metaheuristic",
          "ACO": "Metaheuristic", "ACO-GA": "Metaheuristic"}
