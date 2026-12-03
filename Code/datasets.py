"""Dataset registry, download and caching for the feature-selection benchmark.

Sources (downloaded once, cached as Data/<name>.npz):
  * PMLB (Romano et al., 2022) via GitHub raw files      -> low/medium dimensional data
  * scikit-feature repository (Li et al., 2018) .mat     -> medium/high dimensional data
  * sklearn make_classification                          -> synthetic data with known relevant features
Rows are stratified-subsampled to at most N_MAX (fixed seed) to bound wrapper cost.
Author: Mustafa Muwafak Alobaedy
"""
import os, io, gzip, sys, urllib.request
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "Data")
RAW = os.path.join(DATA, "raw")
N_MAX = 5000
PMLB_URL = "https://github.com/EpistasisLab/pmlb/raw/master/datasets/{0}/{0}.tsv.gz"
SKF_URL = "https://jundongl.github.io/scikit-feature/files/datasets/{0}.mat"

# name -> (source, remote id, group)
REGISTRY = {
    # ---- low-dimensional (p < 50)
    "wdbc":           ("pmlb", "breast_cancer_wisconsin_diagnostic", "low"),
    "german":         ("pmlb", "credit_approval_germany", "low"),
    "ionosphere":     ("pmlb", "ionosphere", "low"),
    "spectf":         ("pmlb", "spectf", "low"),
    "vehicle":        ("pmlb", "vehicle", "low"),
    "segmentation":   ("pmlb", "segmentation", "low"),
    "waveform40":     ("pmlb", "waveform_40", "low"),
    "wine_red":       ("pmlb", "wine_quality_red", "low"),
    "texture":        ("pmlb", "texture", "low"),
    "satimage":       ("pmlb", "satimage", "low"),
    # ---- medium-dimensional (50 <= p <= 1000)
    "sonar":          ("pmlb", "sonar", "medium"),
    "spambase":       ("pmlb", "spambase", "medium"),
    "optdigits":      ("pmlb", "optdigits", "medium"),
    "hill_valley":    ("pmlb", "Hill_Valley_with_noise", "medium"),
    "libras":         ("pmlb", "movement_libras", "medium"),
    "mfeat_factors":  ("pmlb", "mfeat_factors", "medium"),
    "mfeat_pixel":    ("pmlb", "mfeat_pixel", "medium"),
    "musk1":          ("pmlb", "clean1", "medium"),
    "madelon":        ("skf", "madelon", "medium"),
    "isolet":         ("skf", "Isolet", "medium"),
    # ---- high-dimensional (p > 1000)
    "colon":          ("skf", "colon", "high"),
    "allaml":         ("skf", "ALLAML", "high"),
    "prostate":       ("skf", "Prostate_GE", "high"),
    "glioma":         ("skf", "GLIOMA", "high"),
    "lung":           ("skf", "lung", "high"),
    "lymphoma":       ("skf", "lymphoma", "high"),
    "tox171":         ("skf", "TOX_171", "high"),
    "cll_sub":        ("skf", "CLL_SUB_111", "high"),
    "arcene":         ("skf", "arcene", "high"),
    "basehock":       ("skf", "BASEHOCK", "high"),
    # ---- synthetic with ground truth (informative + redundant = relevant)
    "syn_low":        ("syn", dict(n=1000, p=50, inf=5, red=5, k=2, flip=0.02), "synthetic"),
    "syn_mid":        ("syn", dict(n=500, p=500, inf=10, red=10, k=2, flip=0.02), "synthetic"),
    "syn_high":       ("syn", dict(n=200, p=2000, inf=10, red=0, k=2, flip=0.02), "synthetic"),
    "syn_multi":      ("syn", dict(n=1000, p=100, inf=10, red=10, k=3, flip=0.05), "synthetic"),
}


def _fetch(url, dest):
    if not os.path.exists(dest):
        tmp = dest + ".part"
        req = urllib.request.Request(url, headers={"User-Agent": "fs-benchmark/1.0"})
        with urllib.request.urlopen(req, timeout=300) as r, open(tmp, "wb") as f:
            f.write(r.read())
        os.replace(tmp, dest)
    return dest


def _subsample(X, y, seed=0):
    if len(y) <= N_MAX:
        return X, y
    from sklearn.model_selection import train_test_split
    X, _, y, _ = train_test_split(X, y, train_size=N_MAX, stratify=y, random_state=seed)
    return X, y


def _build(name):
    src, rid, group = REGISTRY[name]
    relevant = np.array([], dtype=int)
    if src == "pmlb":
        import pandas as pd
        f = _fetch(PMLB_URL.format(rid), os.path.join(RAW, rid + ".tsv.gz"))
        df = pd.read_csv(f, sep="\t", compression="gzip")
        y = df.pop("target").to_numpy()
        X = df.to_numpy(dtype=float)
    elif src == "skf":
        from scipy.io import loadmat
        f = _fetch(SKF_URL.format(rid), os.path.join(RAW, rid + ".mat"))
        m = loadmat(f)
        X = m["X"]
        X = X.toarray() if hasattr(X, "toarray") else np.asarray(X)
        X = X.astype(float)
        y = np.asarray(m["Y"]).ravel()
    else:
        from sklearn.datasets import make_classification
        c = rid
        X, y = make_classification(n_samples=c["n"], n_features=c["p"], n_informative=c["inf"],
                                   n_redundant=c["red"], n_repeated=0, n_classes=c["k"],
                                   n_clusters_per_class=2, flip_y=c["flip"], class_sep=1.0,
                                   shuffle=False, random_state=2026)
        perm = np.random.RandomState(2026).permutation(c["p"])
        X = X[:, perm]
        inv = np.argsort(perm)              # new position of original column j is inv[j]
        relevant = np.sort(inv[: c["inf"] + c["red"]])
    _, y = np.unique(y, return_inverse=True)
    keep = np.nanstd(X, axis=0) > 0        # drop constant columns
    if relevant.size:
        new_idx = np.cumsum(keep) - 1
        relevant = new_idx[relevant[keep[relevant]]]
    X = X[:, keep]
    X, y = _subsample(X, y)
    np.savez_compressed(os.path.join(DATA, name + ".npz"), X=X, y=y, relevant=relevant,
                        group=group, source=src, remote=str(rid))


def load(name):
    path = os.path.join(DATA, name + ".npz")
    if not os.path.exists(path):
        _build(name)
    d = np.load(path, allow_pickle=False)
    return d["X"], d["y"].astype(int), d["relevant"], str(d["group"])


if __name__ == "__main__":
    os.makedirs(RAW, exist_ok=True)
    names = sys.argv[1:] or list(REGISTRY)
    for nm in names:
        try:
            X, y, rel, g = load(nm)
            cls, cnt = np.unique(y, return_counts=True)
            print(f"{nm:14s} {g:9s} n={X.shape[0]:5d} p={X.shape[1]:6d} k={len(cls):2d} "
                  f"IR={cnt.max()/cnt.min():6.2f} nan={int(np.isnan(X).sum())} rel={len(rel)}", flush=True)
        except Exception as e:
            print(f"{nm:14s} FAILED: {e!r}", flush=True)
