"""Four nature-inspired optimisers working in normalised [0, 1] coordinates.

Every function takes an objective f(X_actual) that accepts an (n, 3) array of actual
factor values and returns n objective values, the lower and upper bounds, and a
NumPy random Generator. It returns (best_x_actual, best_f, convergence_curve, trajectory).
Positions outside the bounds are clipped to the nearest bound.
"""
import numpy as np


def _scale(u, lb, ub):
    return lb + u * (ub - lb)


def fsa(f, lb, ub, rng, pop=30, iters=200, mp_b=0.1):
    """Flamingo search algorithm (Zhiheng and Jianhua 2021)."""
    d = len(lb)
    x = rng.random((pop, d))
    fx = f(_scale(x, lb, ub))
    curve, traj = [], []
    for _ in range(iters):
        order = np.argsort(fx)
        x, fx = x[order], fx[order]
        xb = x[0].copy()
        n_mig = int(round(mp_b * pop))
        n_for = int(rng.random() * (pop - n_mig))
        new = x.copy()
        for i in range(pop):
            if i < n_for:  # foraging: beak scanning + bipedal movement
                e1, e2 = rng.choice([-1, 1], d), rng.choice([-1, 1], d)
                g1, g2 = rng.standard_normal(d), rng.standard_normal(d)
                k = rng.chisquare(8)
                new[i] = (x[i] + e1 * xb + g2 * np.abs(g1 * xb + e2 * x[i])) / k
            else:          # migration towards the best flamingo
                new[i] = x[i] + rng.normal(0, 1.2, d) * (xb - x[i])
        x = np.clip(new, 0, 1)
        fx = f(_scale(x, lb, ub))
        worst = np.argmax(fx)       # elitism
        x[worst] = xb
        fx[worst] = f(_scale(xb[None], lb, ub))[0]
        i = np.argmin(fx)
        curve.append(fx[i])
        traj.append(_scale(x[i], lb, ub))
    i = np.argmin(fx)
    return _scale(x[i], lb, ub), fx[i], np.minimum.accumulate(curve), np.array(traj)


def poa(f, lb, ub, rng, pop=30, iters=200, R=0.2):
    """Pelican optimisation algorithm (Trojovsky and Dehghani 2022)."""
    d = len(lb)
    x = rng.random((pop, d))
    fx = f(_scale(x, lb, ub))
    curve, traj = [], []
    for t in range(iters):
        prey = rng.random(d)
        f_prey = f(_scale(prey[None], lb, ub))[0]
        I = rng.integers(1, 3, (pop, 1))
        r = rng.random((pop, d))
        better = (f_prey < fx)[:, None]
        new = np.clip(np.where(better, x + r * (prey - I * x), x + r * (x - prey)), 0, 1)
        fn = f(_scale(new, lb, ub))
        acc = fn < fx
        x[acc], fx[acc] = new[acc], fn[acc]
        new = np.clip(x + R * (1 - (t + 1) / iters) * (2 * rng.random((pop, d)) - 1) * x, 0, 1)
        fn = f(_scale(new, lb, ub))
        acc = fn < fx
        x[acc], fx[acc] = new[acc], fn[acc]
        i = np.argmin(fx)
        curve.append(fx[i])
        traj.append(_scale(x[i], lb, ub))
    i = np.argmin(fx)
    return _scale(x[i], lb, ub), fx[i], np.minimum.accumulate(curve), np.array(traj)


def gwo(f, lb, ub, rng, pop=30, iters=200):
    """Grey wolf optimiser (Mirjalili et al. 2014)."""
    d = len(lb)
    x = rng.random((pop, d))
    fx = f(_scale(x, lb, ub))
    o = np.argsort(fx)
    leaders = [x[o[k]].copy() for k in range(3)]
    lf = [fx[o[k]] for k in range(3)]
    curve, traj = [], []
    for t in range(iters):
        a = 2 - 2 * t / iters
        new = np.zeros_like(x)
        for L in leaders:
            A = 2 * a * rng.random((pop, d)) - a
            C = 2 * rng.random((pop, d))
            new += L - A * np.abs(C * L - x)
        x = np.clip(new / 3, 0, 1)
        fx = f(_scale(x, lb, ub))
        allx = np.vstack([x, np.array(leaders)])
        allf = np.concatenate([fx, lf])
        o = np.argsort(allf)
        leaders = [allx[o[k]].copy() for k in range(3)]
        lf = [allf[o[k]] for k in range(3)]
        curve.append(lf[0])
        traj.append(_scale(leaders[0], lb, ub))
    return _scale(leaders[0], lb, ub), lf[0], np.minimum.accumulate(curve), np.array(traj)


def woa(f, lb, ub, rng, pop=30, iters=200, b=1.0):
    """Whale optimisation algorithm (Mirjalili and Lewis 2016)."""
    d = len(lb)
    x = rng.random((pop, d))
    fx = f(_scale(x, lb, ub))
    i = np.argmin(fx)
    best, bf = x[i].copy(), fx[i]
    curve, traj = [], []
    for t in range(iters):
        a = 2 - 2 * t / iters
        new = np.empty_like(x)
        for i in range(pop):
            A = 2 * a * rng.random(d) - a
            C = 2 * rng.random(d)
            p, l = rng.random(), rng.uniform(-1, 1)
            if p < 0.5:
                ref = best if np.all(np.abs(A) < 1) else x[rng.integers(pop)]
                new[i] = ref - A * np.abs(C * ref - x[i])
            else:
                new[i] = np.abs(best - x[i]) * np.exp(b * l) * np.cos(2 * np.pi * l) + best
        x = np.clip(new, 0, 1)
        fx = f(_scale(x, lb, ub))
        i = np.argmin(fx)
        if fx[i] < bf:
            best, bf = x[i].copy(), fx[i]
        curve.append(bf)
        traj.append(_scale(best, lb, ub))
    return _scale(best, lb, ub), bf, np.minimum.accumulate(curve), np.array(traj)


ALGORITHMS = {"FSA": fsa, "POA": poa, "GWO": gwo, "WOA": woa}


def iterations_to_converge(curve, tol=1e-4):
    return int(np.argmax(curve <= curve[-1] + tol)) + 1
