"""Variance-based (Sobol) sensitivity indices by Monte Carlo sampling.

First-order indices use the Saltelli (2010) estimator and total-effect indices the
Jansen estimator, with inputs sampled uniformly between the given bounds.
"""
import numpy as np


def sobol_indices(f, lb, ub, n=20000, seed=7):
    rng = np.random.default_rng(seed)
    d = len(lb)
    A = rng.random((n, d))
    B = rng.random((n, d))
    scale = lambda u: lb + u * (ub - lb)
    fA, fB = f(scale(A)), f(scale(B))
    var = np.var(np.concatenate([fA, fB]))
    S1, ST = [], []
    for j in range(d):
        ABj = A.copy()
        ABj[:, j] = B[:, j]
        fAB = f(scale(ABj))
        S1.append(np.mean(fB * (fAB - fA)) / var)
        ST.append(0.5 * np.mean((fA - fAB) ** 2) / var)
    return np.array(S1), np.array(ST)
