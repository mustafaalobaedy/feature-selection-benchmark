"""Main benchmark runner (resumable).

Task = (dataset, method, repeat, fold). Outer protocol: 2 x stratified 5-fold CV (10 outer folds).
Inside every outer training fold: standardisation -> feature selection -> evaluation with 5 classifiers
on the untouched outer test fold.
  * rankers   : accuracy at every k of a grid (curves) + k* chosen per classifier by inner 3-fold CV
  * selectors : subset chosen by the method itself
Each finished task is written atomically to Results/raw/<dataset>/<method>__r<rep>f<fold>.pkl, so the
run can be stopped at any time and restarted with the same command (finished tasks are skipped).
Author: Mustafa Muwafak Alobaedy
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
import sys, time, pickle, argparse, traceback, warnings
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
ROOT = os.path.dirname(HERE)
RAW = os.environ.get("FS_RAW", os.path.join(ROOT, "Results", "raw"))
N_REP, N_FOLD, SEED = 2, 5, 2026


def classifiers(seed):
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.svm import SVC
    from sklearn.ensemble import RandomForestClassifier
    import lightgbm as lgb
    return {
        "kNN": lambda: KNeighborsClassifier(n_neighbors=5),
        "LR": lambda: LogisticRegression(C=1.0, max_iter=2000),
        "SVM": lambda: SVC(C=1.0, gamma="scale"),
        "RF": lambda: RandomForestClassifier(n_estimators=100, n_jobs=1, random_state=seed),
        "LGBM": lambda: lgb.LGBMClassifier(n_estimators=100, learning_rate=0.1, num_leaves=15,
                                           min_child_samples=3, n_jobs=1, random_state=seed, verbose=-1),
    }


def k_grid(p):
    g = {5, 10, 20, 50, 100, 200} | {max(2, int(round(f * p))) for f in (0.1, 0.25, 0.5)}
    return sorted(k for k in g if 1 <= k <= min(p - 1, 200)) or [1]


def scores(y, yp):
    from sklearn.metrics import balanced_accuracy_score, f1_score, matthews_corrcoef
    return (float(balanced_accuracy_score(y, yp)), float(f1_score(y, yp, average="macro")),
            float(matthews_corrcoef(y, yp)))


def outer_split(y, rep, fold):
    from sklearn.model_selection import StratifiedKFold
    skf = StratifiedKFold(n_splits=N_FOLD, shuffle=True, random_state=SEED + rep)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return list(skf.split(np.zeros(len(y)), y))[fold]


def run_task(task):
    ds, method, rep, fold = task
    out = os.path.join(RAW, ds, f"{method}__r{rep}f{fold}.pkl")
    if os.path.exists(out):
        return task, "skip", 0.0
    warnings.filterwarnings("ignore")
    from datasets import load
    from fs_methods import RANKERS, SELECTORS, safe_cv
    from sklearn.preprocessing import StandardScaler
    t_all = time.time()
    X, y, relevant, group = load(ds)
    tr, te = outer_split(y, rep, fold)
    sc = StandardScaler().fit(X[tr])
    Xtr, Xte = sc.transform(X[tr]), sc.transform(X[te])
    ytr, yte = y[tr], y[te]
    seed = SEED + 100 * rep + fold
    clfs = classifiers(seed)
    res = dict(dataset=ds, method=method, rep=rep, fold=fold, n_train=len(tr), p=X.shape[1])
    t0 = time.process_time(); w0 = time.time()
    if method in RANKERS:
        ranking = np.asarray(RANKERS[method](Xtr, ytr, seed))
        res["sel_cpu"], res["sel_wall"] = time.process_time() - t0, time.time() - w0
        res["ranking"] = ranking.astype(np.int32)
        grid = [k for k in k_grid(X.shape[1]) if k <= len(ranking)]
        res["grid"] = grid
        inner = list(safe_cv(ytr, 3, seed).split(Xtr, ytr))
        curve, inner_sc, kstar = {}, {}, {}
        for cn, make in clfs.items():
            curve[cn], inner_sc[cn] = {}, {}
            for k in grid:
                cols = ranking[:k]
                m = make().fit(Xtr[:, cols], ytr)
                curve[cn][k] = scores(yte, m.predict(Xte[:, cols]))
                v = []
                for a, b in inner:
                    mi = make().fit(Xtr[a][:, cols], ytr[a])
                    v.append(scores(ytr[b], mi.predict(Xtr[b][:, cols]))[0])
                inner_sc[cn][k] = float(np.mean(v))
            kstar[cn] = max(grid, key=lambda k: (round(inner_sc[cn][k], 10), -k))
        res.update(curve=curve, inner=inner_sc, kstar=kstar,
                   test={cn: curve[cn][kstar[cn]] for cn in clfs})
    else:
        mask = SELECTORS[method](Xtr, ytr, seed)
        res["sel_cpu"], res["sel_wall"] = time.process_time() - t0, time.time() - w0
        if mask is None:
            res["status"] = "not_applicable"
        else:
            cols = np.where(mask)[0]
            res["subset"] = cols.astype(np.int32)
            res["test"] = {cn: scores(yte, make().fit(Xtr[:, cols], ytr).predict(Xte[:, cols]))
                           for cn, make in clfs.items()}
    res["status"] = res.get("status", "ok")
    res["total_wall"] = time.time() - t_all
    os.makedirs(os.path.dirname(out), exist_ok=True)
    tmp = out + ".part"
    with open(tmp, "wb") as fh:
        pickle.dump(res, fh)
    os.replace(tmp, out)
    return task, res["status"], res["total_wall"]


def safe_run(task):
    try:
        return run_task(task)
    except Exception:
        return task, "ERROR " + traceback.format_exc().replace("\n", " | ")[-600:], 0.0


def cost_key(task, meta):
    ds, method, rep, fold = task
    n, p = meta[ds]
    heavy = method in ("GA", "PSO", "GWO", "WOA", "ACO", "ACO-GA", "Boruta", "Perm-Imp", "SFS")
    return -(min(n, 2000) * p * (10 if heavy else 1))


def main():
    from datasets import REGISTRY, load
    from fs_methods import RANKERS, SELECTORS
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="*", default=list(REGISTRY))
    ap.add_argument("--methods", nargs="*", default=list(RANKERS) + list(SELECTORS))
    ap.add_argument("--folds", type=int, default=N_REP * N_FOLD, help="number of outer folds to run (1..10)")
    ap.add_argument("--workers", type=int, default=7)
    args = ap.parse_args()
    meta = {}
    for ds in args.datasets:
        X, y, _, _ = load(ds)
        meta[ds] = X.shape
    tasks = [(ds, m, f // N_FOLD, f % N_FOLD) for ds in args.datasets for m in args.methods
             for f in range(args.folds)]
    todo = [t for t in tasks if not os.path.exists(os.path.join(RAW, t[0], f"{t[1]}__r{t[2]}f{t[3]}.pkl"))]
    todo.sort(key=lambda t: cost_key(t, meta))
    print(f"[{time.strftime('%F %T')}] tasks total={len(tasks)} todo={len(todo)} workers={args.workers}", flush=True)
    import multiprocessing as mp
    done = 0
    with mp.get_context("fork").Pool(args.workers, maxtasksperchild=20) as pool:
        for task, status, wall in pool.imap_unordered(safe_run, todo, chunksize=1):
            done += 1
            print(f"[{time.strftime('%F %T')}] {done}/{len(todo)} {task} {status} {wall:.1f}s", flush=True)
    print(f"[{time.strftime('%F %T')}] FINISHED", flush=True)


if __name__ == "__main__":
    main()
