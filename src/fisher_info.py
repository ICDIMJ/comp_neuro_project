"""
fisher_info.py — bias-corrected linear Fisher information and redundancy (independent of data source)

Inputs are always the response matrices of the two conditions, x0 (T0, N) and x1 (T1, N) — trial × unit.
Neural h5 data and RNN hidden units alike can be used as-is once passed in this form.

    I_redundancy = I_shuffle − I_real
    - I_real    : linear Fisher information from the actual covariance (noise correlations included)
    - I_shuffle : with noise correlations removed = sum of per-unit Fisher information

References
- Kanitscheider et al. (2015) bias correction, Liu et al. (2026) Supplementary Eq. S2, S10, S13–S15 (extended to T0 ≠ T1)
- unit combinations: Liu et al. (2026) "Controlling size of neural population" — up to n_rep distinct combinations

Functions
- fisher_bias_corrected(x0, x1)                       → I_real, I_shuffle
- valid_units(x0, x1)                                 → indices of units to analyze
- unit_combinations(units, n_units, n_rep, rng)        → generator of distinct unit combinations
- subsampled_capped(x0, x1, n_units, cap0, cap1, ...)  → I_real, I_shuffle, I_redundancy averaged over combinations (dict)

(moved from code/src/redundancy.py and redundancy_controls.py; computations unchanged)
"""
from itertools import combinations
from math import comb

import numpy as np

DELTA_S = 1.0   # two categorical conditions, so Δs = 1 by convention


def fisher_bias_corrected(x0, x1, delta_s=DELTA_S, return_var=False):
    """
    Compute bias-corrected linear Fisher information from the population responses of two conditions (T0 ≠ T1 allowed).

    f'        = (mean(x1) − mean(x0)) / Δs
    S         = pooled covariance, denominator T0 + T1 − 2
    I_real    = f'ᵀ S⁻¹ f' · (T0+T1−N−3)/(T0+T1−2) − (T0+T1)·N / (T0·T1·Δs²)
    I_shuffle = Σ_i [ f'_i² / S_ii · (T0+T1−4)/(T0+T1−2) − (T0+T1) / (T0·T1·Δs²) ]

    Returns: (I_real, I_shuffle), or, if return_var=True, (I_real, I_shuffle, var_real, var_shuffle)
    """
    T0, N = x0.shape
    T1 = x1.shape[0]
    if x1.shape[1] != N:
        raise ValueError("both conditions must have the same number of units")
    v = T0 + T1 - 2
    if v - N - 1 <= 0:
        raise ValueError(f"too few trials: T0={T0}, T1={T1}, N={N} (need T0+T1 > N + 3)")

    fprime = (x1.mean(axis=0) - x0.mean(axis=0)) / delta_s
    d0, d1 = x0 - x0.mean(axis=0), x1 - x1.mean(axis=0)
    cov = np.atleast_2d((d0.T @ d0 + d1.T @ d1) / v)
    gamma = (T0 + T1) / (T0 * T1 * delta_s ** 2)

    i_naive = float(fprime @ np.linalg.solve(cov, fprime))
    i_real = i_naive * (v - N - 1) / v - gamma * N

    var = np.diag(cov)
    i_single = (fprime ** 2 / var) * (v - 2) / v - gamma
    i_shuffle = float(i_single.sum())
    if not return_var:
        return i_real, i_shuffle

    def _var(I, p):
        a = 2 / ((v - p) * (v - p - 3))
        b = (v - p - 1) / ((v - p) * (v - p - 3))
        return (a + 2 * b) * I ** 2 + (6 * a + 12 * b + 4) * gamma * I + (3 * a + 6 * b + 2) * gamma ** 2 * p

    return i_real, i_shuffle, float(_var(i_real, N)), float(sum(_var(I, 1) for I in i_single))


def valid_units(x0, x1, max_nan=0.2, min_mean=0.1):
    """
    Candidate units for analysis.
    - fraction of missing (NaN) trials ≤ max_nan in each condition
    - variance > 0 in each condition (needed to invert the covariance)
    - mean over both conditions combined ≥ min_mean (0.1 spikes per 600 ms window ≈ 0.17 Hz)
    """
    ok = np.ones(x0.shape[1], dtype=bool)
    for x in (x0, x1):
        ok &= np.isnan(x).mean(axis=0) <= max_nan
        ok &= np.nan_to_num(np.nanvar(x, axis=0, ddof=1)) > 0
    ok &= np.nanmean(np.concatenate([x0, x1]), axis=0) >= min_mean
    return np.flatnonzero(ok)


def unit_combinations(units, n_units, n_rep, rng):
    """
    Yield unit combinations (n_units each) one at a time.
    - if the number of possible combinations ≤ n_rep: every combination once, in random order
    - otherwise: keep drawing distinct combinations at random (no combination repeats)
    """
    units = np.asarray(units)
    total = comb(len(units), n_units)
    if total <= n_rep:
        combos = list(combinations(units.tolist(), n_units))
        for i in rng.permutation(len(combos)):
            yield np.array(combos[i])
        return
    seen = set()
    while len(seen) < total:
        c = tuple(sorted(rng.choice(units, n_units, replace=False).tolist()))
        if c in seen:
            continue
        seen.add(c)
        yield np.array(c)


def subsampled_capped(x0, x1, n_units, cap0, cap1, n_min=15, n_rep=1000, rng=None, units=None):
    """
    Compute Fisher information for each distinct unit combination (n_units units) and average over up to n_rep of them.

    - units: candidate units (valid_units(x0, x1) if None)
    - for each combination, use only trials in which all drawn units were recorded (no NaN), up to cap per condition at random
    - discard the combination if fewer than n_min trials remain in a condition, or if any unit has zero variance in the drawn trials
    - at most n_rep × 5 attempts. Returns None if the valid combinations are fewer than half the target (min(n_rep, number of possible combinations))

    Returns: dict(I_real, I_shuffle, I_redundancy, n_units, n_valid_units, n_rep_used, n_combos_target,
                  T0_used, T1_used) or None
    """
    rng = np.random.default_rng(rng)
    if units is None:
        units = valid_units(x0, x1)
    if len(units) < n_units:
        return None
    target = min(n_rep, comb(len(units), n_units))
    vals, t_used, tries = [], [], 0
    for u in unit_combinations(units, n_units, n_rep, rng):
        if len(vals) >= n_rep or tries >= n_rep * 5:
            break
        tries += 1
        ok0 = np.flatnonzero(~np.isnan(x0[:, u]).any(axis=1))
        ok1 = np.flatnonzero(~np.isnan(x1[:, u]).any(axis=1))
        if len(ok0) > cap0:
            ok0 = rng.choice(ok0, cap0, replace=False)
        if len(ok1) > cap1:
            ok1 = rng.choice(ok1, cap1, replace=False)
        if min(len(ok0), len(ok1)) < n_min:
            continue
        a, b = x0[np.ix_(ok0, u)], x1[np.ix_(ok1, u)]
        if (a.var(axis=0) == 0).any() or (b.var(axis=0) == 0).any():
            continue
        vals.append(fisher_bias_corrected(a, b))
        t_used.append((len(ok0), len(ok1)))
    if len(vals) < max(1, target // 2):
        return None
    vals, t_used = np.array(vals), np.array(t_used)
    i_real, i_shuffle = vals.mean(axis=0)
    return dict(I_real=i_real, I_shuffle=i_shuffle, I_redundancy=i_shuffle - i_real,
                n_units=n_units, n_valid_units=len(units), n_rep_used=len(vals), n_combos_target=int(target),
                T0_used=int(np.median(t_used[:, 0])), T1_used=int(np.median(t_used[:, 1])))
