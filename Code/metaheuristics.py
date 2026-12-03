"""Binary metaheuristic wrappers for feature selection.

Common protocol (identical for every algorithm):
  * population N = 20, T = 30 iterations  ->  N * (T + 1) = 620 fitness evaluations
  * the same initial population (agent i has inclusion probability d_i ~ U(0.05, 0.5)) for a given seed
  * fitness f(S) = 0.99 * (1 - balanced accuracy of 5-NN, 3-fold CV) + 0.01 * |S| / p   (minimised)
  * the best subset ever evaluated is returned
Continuous algorithms (PSO, GWO, WOA) are binarised with the S-shaped (sigmoid) transfer function.
Author: Mustafa Muwafak Alobaedy
"""
import numpy as np

N_POP, T_ITER = 20, 30


def init_population(p, rng, n=N_POP):
    d = rng.uniform(0.05, 0.5, size=(n, 1))
    pop = rng.rand(n, p) < d
    for i in range(n):
        if not pop[i].any():
            pop[i, rng.randint(p)] = True
    return pop


class Tracker:
    def __init__(self, f):
        self.f, self.best_f, self.best = f, np.inf, None

    def __call__(self, mask):
        v = self.f(mask)
        if v < self.best_f:
            self.best_f, self.best = v, mask.copy()
        return v


def _sig(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))


def _binarise(pos, rng, gain=10.0):
    """S-shaped transfer for positions centred on 0.5 (bGWO-style)."""
    return rng.rand(*pos.shape) < _sig(gain * (pos - 0.5))


# --------------------------------------------------------------------------- GA
def _tournament(fit, rng, k=3):
    c = rng.randint(len(fit), size=k)
    return c[np.argmin(fit[c])]


def _ga_offspring(pop, fit, rng, n_child, pc=0.9, pm=None):
    p = pop.shape[1]
    pm = pm if pm is not None else max(1.0 / p, 0.01 if p < 100 else 1.0 / p)
    kids = []
    while len(kids) < n_child:
        a, b = pop[_tournament(fit, rng)], pop[_tournament(fit, rng)]
        if rng.rand() < pc:
            m = rng.rand(p) < 0.5
            c1, c2 = np.where(m, a, b), np.where(m, b, a)
        else:
            c1, c2 = a.copy(), b.copy()
        for c in (c1, c2):
            flip = rng.rand(p) < pm
            c[flip] = ~c[flip]
            kids.append(c)
    return np.array(kids[:n_child])


def ga(f, p, seed, eta=None):
    """Genetic algorithm (Holland 1975): tournament(3), uniform crossover (0.9), bit-flip, elitism 1."""
    rng = np.random.RandomState(seed)
    tr = Tracker(f)
    pop = init_population(p, rng)
    fit = np.array([tr(x) for x in pop])
    for _ in range(T_ITER):
        elite = pop[np.argmin(fit)].copy()
        kids = _ga_offspring(pop, fit, rng, N_POP - 1)
        kfit = np.array([tr(x) for x in kids])
        pop = np.vstack([elite[None], kids])
        fit = np.concatenate([[fit.min()], kfit])
    return tr.best


# --------------------------------------------------------------------------- PSO
def pso(f, p, seed, eta=None, c1=2.0, c2=2.0, vmax=6.0):
    """Binary PSO (Kennedy & Eberhart 1997) with linearly decreasing inertia 0.9 -> 0.4."""
    rng = np.random.RandomState(seed)
    tr = Tracker(f)
    x = init_population(p, rng)
    v = rng.uniform(-1, 1, size=x.shape)
    fit = np.array([tr(a) for a in x])
    pbest, pfit = x.copy(), fit.copy()
    for t in range(T_ITER):
        w = 0.9 - 0.5 * t / max(1, T_ITER - 1)
        g = pbest[np.argmin(pfit)]
        r1, r2 = rng.rand(*x.shape), rng.rand(*x.shape)
        v = w * v + c1 * r1 * (pbest.astype(float) - x) + c2 * r2 * (g.astype(float) - x)
        v = np.clip(v, -vmax, vmax)
        x = rng.rand(*x.shape) < _sig(v)
        fit = np.array([tr(a) for a in x])
        better = fit < pfit
        pbest[better], pfit[better] = x[better], fit[better]
    return tr.best


# --------------------------------------------------------------------------- GWO
def gwo(f, p, seed, eta=None):
    """Binary grey wolf optimizer (Mirjalili et al. 2014; Emary et al. 2016, sigmoid transfer)."""
    rng = np.random.RandomState(seed)
    tr = Tracker(f)
    b = init_population(p, rng)
    pos = b.astype(float)
    fit = np.array([tr(a) for a in b])
    for t in range(T_ITER):
        order = np.argsort(fit)
        leaders = pos[order[:3]].copy()
        a = 2 - 2 * t / T_ITER
        new = np.zeros_like(pos)
        for L in leaders:
            A = 2 * a * rng.rand(*pos.shape) - a
            C = 2 * rng.rand(*pos.shape)
            new += L - A * np.abs(C * L - pos)
        pos = np.clip(new / 3.0, -0.5, 1.5)
        b = _binarise(pos, rng)
        fit = np.array([tr(m) for m in b])
        pos = np.where(b, np.maximum(pos, 0.5), np.minimum(pos, 0.5))   # keep position consistent with mask
    return tr.best


# --------------------------------------------------------------------------- WOA
def woa(f, p, seed, eta=None, bconst=1.0):
    """Binary whale optimization algorithm (Mirjalili & Lewis 2016; sigmoid transfer)."""
    rng = np.random.RandomState(seed)
    tr = Tracker(f)
    b = init_population(p, rng)
    pos = b.astype(float)
    fit = np.array([tr(m) for m in b])
    best_pos = pos[np.argmin(fit)].copy()
    best_fit = fit.min()
    for t in range(T_ITER):
        a = 2 - 2 * t / T_ITER
        new = np.empty_like(pos)
        for i in range(N_POP):
            A = 2 * a * rng.rand() - a
            C = 2 * rng.rand()
            if rng.rand() < 0.5:
                ref = best_pos if abs(A) < 1 else pos[rng.randint(N_POP)]
                new[i] = ref - A * np.abs(C * ref - pos[i])
            else:
                l = rng.uniform(-1, 1)
                new[i] = np.abs(best_pos - pos[i]) * np.exp(bconst * l) * np.cos(2 * np.pi * l) + best_pos
        pos = np.clip(new, -0.5, 1.5)
        b = _binarise(pos, rng)
        fit = np.array([tr(m) for m in b])
        pos = np.where(b, np.maximum(pos, 0.5), np.minimum(pos, 0.5))
        if fit.min() < best_fit:
            best_fit, best_pos = fit.min(), pos[np.argmin(fit)].copy()
    return tr.best


# --------------------------------------------------------------------------- ACO (ACS-style)
class _ACS:
    """Binary ant colony system for FS: two pheromone trails per feature (select / skip),
    heuristic = rank-normalised ANOVA-F score, ACS pseudo-random proportional rule (q0),
    local pheromone update and global-best update (Dorigo & Gambardella 1997; Kashef & Nezamabadi-pour 2015)."""

    def __init__(self, p, rng, eta, beta=1.0, q0=0.2, rho=0.2, phi=0.1, d0=0.25):
        self.p, self.rng, self.beta, self.q0, self.rho, self.phi = p, rng, beta, q0, rho, phi
        r = np.argsort(np.argsort(eta if eta is not None else np.zeros(p)))
        self.eta1 = 0.1 + 0.9 * r / max(1, p - 1)
        self.eta0 = 1.1 - self.eta1
        self.t0_init = 1.0
        self.t1_init = d0 / (1 - d0)
        self.tau1 = np.full(p, self.t1_init)
        self.tau0 = np.full(p, self.t0_init)

    def construct(self):
        a = self.tau1 * self.eta1 ** self.beta
        b = self.tau0 * self.eta0 ** self.beta
        prob = a / (a + b)
        exploit = self.rng.rand(self.p) < self.q0
        sel = np.where(exploit, a > b, self.rng.rand(self.p) < prob)
        if not sel.any():
            sel[np.argmax(prob)] = True
        # ACS local update on the decisions taken
        self.tau1[sel] = (1 - self.phi) * self.tau1[sel] + self.phi * self.t1_init
        self.tau0[~sel] = (1 - self.phi) * self.tau0[~sel] + self.phi * self.t0_init
        return sel

    def global_update(self, best, best_f):
        dep = 1.0 - best_f
        self.tau1[best] = (1 - self.rho) * self.tau1[best] + self.rho * dep * 2
        self.tau0[~best] = (1 - self.rho) * self.tau0[~best] + self.rho * dep * 2
        np.clip(self.tau1, 0.01, 5, out=self.tau1)
        np.clip(self.tau0, 0.01, 5, out=self.tau0)


def aco(f, p, seed, eta=None):
    rng = np.random.RandomState(seed)
    tr = Tracker(f)
    # the shared initial population is evaluated first so every algorithm starts from the same points
    for m in init_population(p, rng):
        tr(m)
    colony = _ACS(p, rng, eta)
    colony.global_update(tr.best, tr.best_f)
    for _ in range(T_ITER):
        for _ in range(N_POP):
            tr(colony.construct())
        colony.global_update(tr.best, tr.best_f)
    return tr.best


def aco_ga(f, p, seed, eta=None):
    """Hybrid ACS + GA (in the spirit of Alobaedy & Ku-Mahamud 2014): each iteration N/2 ants are
    constructed by the colony and N/2 offspring are bred by GA operators from the ants + elite archive."""
    rng = np.random.RandomState(seed)
    tr = Tracker(f)
    pop = init_population(p, rng)
    fit = np.array([tr(m) for m in pop])
    colony = _ACS(p, rng, eta)
    colony.global_update(tr.best, tr.best_f)
    half = N_POP // 2
    for _ in range(T_ITER):
        ants = np.array([colony.construct() for _ in range(half)])
        afit = np.array([tr(m) for m in ants])
        pool = np.vstack([pop, ants]); pfit = np.concatenate([fit, afit])
        kids = _ga_offspring(pool, pfit, rng, N_POP - half)
        kfit = np.array([tr(m) for m in kids])
        allp = np.vstack([pool, kids]); allf = np.concatenate([pfit, kfit])
        keep = np.argsort(allf)[:N_POP]
        pop, fit = allp[keep], allf[keep]
        colony.global_update(tr.best, tr.best_f)
    return tr.best


ALGORITHMS = {"GA": ga, "PSO": pso, "GWO": gwo, "WOA": woa, "ACO": aco, "ACO-GA": aco_ga}
