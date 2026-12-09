"""
navfdbk.py — difference in ACC state between navigation start and just after fdbk (notebook 05)

s = time point: 0 = 0–0.6 s after navigation start, 1 = 0–0.6 s after fdbk
- R trials with navigation < 0.6 s are excluded (fdbk would fall inside the nav window)
- cell = role × outcome (actor_R, actor_NR, observer_R, observer_NR), computed separately per cell
- trial counts of the 4 cells matched to the smallest cell (cap): cap trials drawn at random per cell, per combination
- no trial is used at both time points: the cap drawn trials are randomly halved per combination → one half for the nav window, the other for the fdbk window
  (because the bias-correction formula assumes the two conditions are estimated from independent trials)
- candidate units: same as 02 (tc.main_units, based on the fdbk 0–3 s mean)
"""
from math import comb
from pathlib import Path

import numpy as np
import pandas as pd

import fisher_info as fi
import h5_data as hd
import h5_timecourse as tc

WIDTH = 0.6
NAV_MIN = 0.6
CELLS = (("actor", 1, "actor_R"), ("actor", 0, "actor_NR"), ("observer", 1, "observer_R"), ("observer", 0, "observer_NR"))


def session_epochs(h5_path, nwb_path, r_min=NAV_MIN):
    """Xn, Xf (trial, kept unit): 0–0.6 s after nav start / after fdbk, candidate units, per-cell trial masks, trial table
    r_min: only R trials with navigation ≥ r_min are used (default 0.6 s; 3.5 s for the interval-matched comparison in 07)"""
    X, s, roles, tr = tc.session_data(h5_path, nwb_path)              # 9 windows relative to fdbk (same as 02)
    counts, offsets, t_start = hd.load_h5_counts(h5_path)
    keep = hd.kept_units(h5_path)
    Xn = tc.sliding_from_fdbk(counts[:, keep], offsets, t_start, np.zeros(len(tr)), starts=(0.0,), width=WIDTH)[0]
    Xf = X[0]                                                          # tc.STARTS[0] = 0.0, width 0.6 s
    units = tc.main_units(X, s, roles)
    ok = ~((s == 1) & (tr.h5_fdbk_from_nav.to_numpy() < r_min))
    cells = {name: roles[role] & (s == rw) & ok for role, rw, name in CELLS}
    return Xn, Xf, units, cells, tr


def split_fisher(Xn, Xf, idx, units, n_units, cap, n_min=15, n_rep=1000, rng=None):
    """One cell: Fisher per combination (cap random trials → half nav / half fdbk), averaged over up to n_rep. None on failure"""
    rng = np.random.default_rng(rng)
    if len(units) < n_units:
        return None
    target = min(n_rep, comb(len(units), n_units))
    vals, t_used, tries = [], [], 0
    for u in fi.unit_combinations(units, n_units, n_rep, rng):
        if len(vals) >= n_rep or tries >= n_rep * 5:
            break
        tries += 1
        good = idx[~(np.isnan(Xn[np.ix_(idx, u)]).any(axis=1) | np.isnan(Xf[np.ix_(idx, u)]).any(axis=1))]
        pick = rng.permutation(good)[:cap]
        h = len(pick) // 2
        if h < n_min:
            continue
        a, b = Xn[np.ix_(pick[:h], u)], Xf[np.ix_(pick[h:2 * h], u)]
        if (a.var(axis=0) == 0).any() or (b.var(axis=0) == 0).any():
            continue
        vals.append(fi.fisher_bias_corrected(a, b))
        t_used.append(h)
    if len(vals) < max(1, target // 2):
        return None
    i_real, i_shuffle = np.array(vals).mean(axis=0)
    return dict(I_real=i_real, I_shuffle=i_shuffle, I_redundancy=i_shuffle - i_real, n_rep_used=len(vals),
                n_combos_target=int(target), half_used=int(np.median(t_used)))


def run_session(h5_path, nwb_path, monkey, date, n_units=10, n_min=15, n_rep=1000, seed=0, r_min=NAV_MIN):
    Xn, Xf, units, cells, tr = session_epochs(h5_path, nwb_path, r_min)
    sizes = {k: int(m.sum()) for k, m in cells.items()}
    cap = min(sizes.values())
    rows = []
    for k, (role, rw, name) in enumerate(CELLS):
        base = dict(monkey=monkey, date=str(date), cell=name, role=role, outcome="R" if rw else "NR",
                    n_trials=sizes[name], cap=cap, half_target=cap // 2, n_units=n_units, n_valid_units=len(units), r_min=r_min,
                    n_R_excluded=int(((tr.reward == 1) & (tr.h5_fdbk_from_nav < r_min)).sum()))
        if cap // 2 < n_min:
            rows.append({**base, "skipped": "too few trials"}); continue
        if len(units) < n_units:
            rows.append({**base, "skipped": "too few valid units"}); continue
        res = split_fisher(Xn, Xf, np.flatnonzero(cells[name]), units, n_units, cap, n_min, n_rep, rng=seed + k)
        rows.append({**base, **(res or {}), "skipped": "" if res else "too few valid combinations"})
    return rows


def run_all(sessions, out_dir, n_units=10, n_rep=1000, seed=0, verbose=True, r_min=NAV_MIN):
    """Save each session to parts/ (resumable) → navfdbk_N{n}.csv"""
    out_dir = Path(out_dir)
    parts = out_dir / "parts"
    parts.mkdir(parents=True, exist_ok=True)
    for i, r in enumerate(sessions.itertuples()):
        f = parts / f"{r.monkey}_{r.date}_N{n_units}.csv"
        if f.exists():
            continue
        pd.DataFrame(run_session(r.h5_path, r.nwb_path, r.monkey, r.date, n_units=n_units,
                                 n_rep=n_rep, seed=seed, r_min=r_min)).to_csv(f, index=False)
        if verbose:
            print(f"[{i + 1}/{len(sessions)}] {r.monkey} {r.date} done")
    out = pd.concat([pd.read_csv(f, dtype={"date": str}) for f in sorted(parts.glob(f"*_N{n_units}.csv"))],
                    ignore_index=True)
    out.to_csv(out_dir / f"navfdbk_N{n_units}.csv", index=False)
    return out
