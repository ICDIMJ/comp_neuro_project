"""
h5_timecourse.py — time course of Fisher information · redundancy for outcome information (R vs NR) over 0–3 s after the outcome (fdbk)

Design
- s      = outcome of trial k: 0 = NR (not rewarded), 1 = R (rewarded)
- split  = this monkey's role on trial k: actor (experiences its own outcome) / observer (watches the partner's outcome)
- window = 600 ms windows relative to fdbk, stepped by 300 ms: [0, 0.6), [0.3, 0.9), …, [2.4, 3.0) → 9 windows
           (Chen et al. 2026: "sliding window of 600 ms with a 300-ms step size over the 3 s following outcome onset")
           600 ms window = sum of 6 non-overlapping 100 ms h5 windows
- unit   = presence ratio ≥ 0.9 (h5_data.kept_units), restricted to units that pass valid_units
           for both actor and observer (intersection) on the response over **all of 0–3 s (mean of 9 windows)**. The same candidates are used at every time point.
           (selecting on the first post-outcome window alone would drop late-responding neurons at every time point and could underestimate later information)
- trial  = for each condition (R, NR), matched to the smaller of the actor/observer counts (cap) → both roles compared under the same conditions
- calc   = fisher_info.subsampled_capped: mean over up to n_rep combinations of N units

The core function timecourse_cells(X, s, roles, ...), independent of data source, is kept separate.
RNN hidden units get the same computation once X (time, trial, unit) · s · roles are built and passed in.
"""
from pathlib import Path

import numpy as np
import pandas as pd

import fisher_info as fi
import h5_data as hd

STARTS = np.round(np.arange(0.0, 2.41, 0.3), 2)   # window starts (relative to fdbk, s)
WIDTH = 0.6


def sliding_from_fdbk(counts, offsets, t_start, fdbk_from_nav, starts=STARTS, width=WIDTH):
    """
    (time, trial, unit): for each trial, sum of non-overlapping 100 ms windows from fdbk + start over width. NaN if out of range.
    h5 bins lie on a 10 ms grid relative to navigation start and fdbk falls between grid points, so the first bin is set
    to the nearest grid point ≤ fdbk + start (shifted earlier by at most 10 ms). The last window [2.4, 3.0) is also built for every trial.
    """
    n_win = int(round(width / 0.1))
    out = np.full((len(starts), len(fdbk_from_nav), counts.shape[1]), np.nan)
    step = int(round(0.1 / 0.01))        # 100 ms = 10 h5 bins (bin step 10 ms)
    for i, (a, b, fb) in enumerate(zip(offsets[:-1], offsets[1:], fdbk_from_nav)):
        ts = t_start[: b - a]
        for k, s0 in enumerate(starts):
            # first bin of a window = 10 ms grid point at or just before fdbk + start → then n_win windows, 10 bins apart (windows shifted earlier by at most 10 ms)
            i0 = np.searchsorted(ts, fb + s0 + 1e-9) - 1
            idx = i0 + step * np.arange(n_win)
            if i0 < 0 or idx[-1] >= len(ts):
                continue
            out[k, i] = counts[a + idx].sum(axis=0)
    return out


def main_units(X, s, roles, ref="all"):
    """Candidate units: intersection over all roles of valid_units (R vs NR) on the reference response (ref)."""
    s = np.asarray(s, dtype=float)
    Xref = np.nanmean(X, axis=0) if ref == "all" else X[ref]   # (trial, unit)
    units = None
    for m in roles.values():
        v = fi.valid_units(Xref[m & (s == 0)], Xref[m & (s == 1)])
        units = v if units is None else np.intersect1d(units, v)
    return units


def timecourse_cells(X, s, roles, starts=STARTS, n_units=10, n_min=15, n_rep=1000, rng=None, ref="all", units=None):
    """
    Core computation, independent of data source.

    X     : (time, trial, unit) responses
    s     : (trial,) 0/1 condition (excluded if NaN)
    roles : dict name → (trial,) bool mask  (e.g. {"actor": ..., "observer": ...})
    ref   : reference for choosing candidate units. "all" = mean over all time points (default), int = that single time point
    units : candidate units chosen outside and passed in (so control analyses use the same candidates as the main analysis). If None, chosen by the rule above

    Returns: list of rows (role, start, I_real, I_shuffle, I_redundancy, ...)
    """
    rng = np.random.default_rng(rng)
    s = np.asarray(s, dtype=float)
    groups = {r: (m & (s == 0), m & (s == 1)) for r, m in roles.items()}
    cap0 = int(min(g0.sum() for g0, _ in groups.values()))
    cap1 = int(min(g1.sum() for _, g1 in groups.values()))
    if units is None:
        units = main_units(X, s, roles, ref)
    rows = []
    for k, st in enumerate(starts):
        for role, (g0, g1) in groups.items():
            base = dict(role=role, start=float(st), n_units=n_units, n_valid_units=len(units),
                        n_NR=int(g0.sum()), n_R=int(g1.sum()), cap_NR=cap0, cap_R=cap1)
            if min(cap0, cap1) < n_min:
                rows.append({**base, "skipped": "too few trials"}); continue
            if len(units) < n_units:
                rows.append({**base, "skipped": "too few valid units"}); continue
            res = fi.subsampled_capped(X[k][g0], X[k][g1], n_units, cap0, cap1, n_min, n_rep, rng, units=units)
            rows.append({**base, **(res or {}), "skipped": "" if res else "too few valid combinations"})
    return rows


def session_data(h5_path, nwb_path, starts=STARTS, pr_min=hd.PR_MIN):
    """One h5 session → X (time, trial, kept unit), s (R=1/NR=0), roles, trial table."""
    tr = hd.join_nwb_trials(h5_path, nwb_path)
    counts, offsets, t_start = hd.load_h5_counts(h5_path)
    keep = hd.kept_units(h5_path, pr_min=pr_min)
    X = sliding_from_fdbk(counts[:, keep], offsets, t_start, tr["h5_fdbk_from_nav"].to_numpy(), starts)
    s = tr["reward"].to_numpy(float)
    actor = tr["is_actor"].to_numpy(bool)
    return X, s, {"actor": actor, "observer": ~actor}, tr


def run_session(h5_path, nwb_path, monkey, date, starts=STARTS, n_units=10, n_min=15, n_rep=1000, seed=0):
    X, s, roles, _ = session_data(h5_path, nwb_path, starts)
    rows = timecourse_cells(X, s, roles, starts, n_units, n_min, n_rep, rng=seed)
    for r in rows:
        r.update(monkey=monkey, date=str(date), n_kept_units=X.shape[2])
    return rows


def run_all(sessions, out_dir, n_units=10, n_rep=1000, seed=0, verbose=True, **kw):
    """
    Save each session's results to parts/ (an interrupted run can resume) and combine them at the end.
    sessions: h5_data.analysis_sessions() format (h5_path, nwb_path, monkey, date)
    """
    out_dir = Path(out_dir)
    parts = out_dir / "parts"
    parts.mkdir(parents=True, exist_ok=True)
    for i, r in enumerate(sessions.itertuples()):
        f = parts / f"{r.monkey}_{r.date}_N{n_units}_v3.csv"
        if f.exists():
            continue
        rows = run_session(r.h5_path, r.nwb_path, r.monkey, r.date, n_units=n_units, n_rep=n_rep, seed=seed, **kw)
        pd.DataFrame(rows).to_csv(f, index=False)
        if verbose:
            print(f"[{i + 1}/{len(sessions)}] {r.monkey} {r.date} done")
    out = pd.concat([pd.read_csv(f, dtype={"date": str}) for f in sorted(parts.glob(f"*_N{n_units}_v3.csv"))],
                    ignore_index=True)
    out.to_csv(out_dir / f"timecourse_N{n_units}.csv", index=False)
    return out


# ════════════════════════════════════════════════════════════
# 02b control: movement time (navigation start → fdbk)
# ════════════════════════════════════════════════════════════
TERTILES = ("short", "mid", "long")


def nav_tertiles(tr, roles):
    """
    Split R trials into thirds by movement time (navigation start → fdbk), per role → (trial,) string array.
    NR and other trials get ''.
    """
    nav = tr["h5_fdbk_from_nav"].to_numpy()
    R = tr["reward"].to_numpy() == 1
    lab = np.array([""] * len(tr), dtype=object)
    for m in roles.values():
        idx = np.flatnonzero(m & R)
        order = idx[np.argsort(nav[idx], kind="stable")]
        for g, part in zip(TERTILES, np.array_split(order, 3)):
            lab[part] = g
    return lab


def run_session_control(h5_path, nwb_path, monkey, date, starts=STARTS, n_units=10, n_min=15, n_rep=300, seed=0):
    """
    R_short / R_mid / R_long each compared with NR (R split into thirds by movement time, per role).
    Candidate units fixed to those of the main analysis (all R vs NR) → differences among the three comparisons do not come from different neuron sets.
    """
    X, s, roles, tr = session_data(h5_path, nwb_path, starts)
    units = main_units(X, s, roles)
    lab = nav_tertiles(tr, roles)
    nav = tr["h5_fdbk_from_nav"].to_numpy()
    rows = []
    for k, g in enumerate(TERTILES):
        s_g = np.where(s == 0, 0.0, np.where(lab == g, 1.0, np.nan))
        part = timecourse_cells(X, s_g, roles, starts, n_units, n_min, n_rep, rng=seed + k, units=units)
        for r in part:
            m = roles[r["role"]]
            r.update(group=g, monkey=monkey, date=str(date), n_kept_units=X.shape[2],
                     nav_R_median=float(np.median(nav[m & (lab == g)])),
                     nav_NR_median=float(np.median(nav[m & (s == 0)])))
        rows += part
    return rows


def run_all_control(sessions, out_dir, n_units=10, n_rep=300, seed=0, verbose=True):
    out_dir = Path(out_dir)
    parts = out_dir / "parts"
    parts.mkdir(parents=True, exist_ok=True)
    tag = f"N{n_units}_rep{n_rep}_ctrl-nav"
    for i, r in enumerate(sessions.itertuples()):
        f = parts / f"{r.monkey}_{r.date}_{tag}.csv"
        if f.exists():
            continue
        pd.DataFrame(run_session_control(r.h5_path, r.nwb_path, r.monkey, r.date,
                                         n_units=n_units, n_rep=n_rep, seed=seed)).to_csv(f, index=False)
        if verbose:
            print(f"[{i + 1}/{len(sessions)}] {r.monkey} {r.date} done")
    out = pd.concat([pd.read_csv(f, dtype={"date": str}) for f in sorted(parts.glob(f"*_{tag}.csv"))], ignore_index=True)
    out.to_csv(out_dir / f"control_nav_{tag}.csv", index=False)
    return out


# ════════════════════════════════════════════════════════════
# 03 neuron-count curve
# ════════════════════════════════════════════════════════════
CURVE_N = (2, 4, 6, 8, 10, 15, 20)
CURVE_STARTS = (0.3, 1.2, 2.1)   # 0.9 s apart, non-overlapping windows: peak · middle · late


def run_curve_session(h5_path, nwb_path, monkey, date, n_list=CURVE_N, curve_starts=CURVE_STARTS,
                      n_rep=1000, seed=0):
    """
    R vs NR × actor/observer, 3 windows, N = 2–20.
    - candidate units as in 02 (valid_units on the 9-window mean, intersection of both roles)
    - to use the same sessions at every N, sessions with fewer than max(n_list) candidates are skipped entirely
    - minimum trials per condition = max(15, N + 1)
    """
    X, s, roles, _ = session_data(h5_path, nwb_path, STARTS)
    units = main_units(X, s, roles)
    keep = [int(np.flatnonzero(np.isclose(STARTS, st))[0]) for st in curve_starts]
    Xc = X[keep]
    rows = []
    if len(units) < max(n_list):
        return [dict(monkey=monkey, date=str(date), n_valid_units=len(units), skipped=f"valid units < {max(n_list)}")]
    for n in n_list:
        part = timecourse_cells(Xc, s, roles, np.array(curve_starts), n_units=n, n_min=max(15, n + 1),
                                n_rep=n_rep, rng=seed + n, units=units)
        for r in part:
            r.update(monkey=monkey, date=str(date))
        rows += part
    return rows


def run_curve_all(sessions, out_dir, n_rep=1000, seed=0, verbose=True):
    out_dir = Path(out_dir)
    parts = out_dir / "parts"
    parts.mkdir(parents=True, exist_ok=True)
    tag = f"curve_rep{n_rep}"
    for i, r in enumerate(sessions.itertuples()):
        f = parts / f"{r.monkey}_{r.date}_{tag}.csv"
        if f.exists():
            continue
        pd.DataFrame(run_curve_session(r.h5_path, r.nwb_path, r.monkey, r.date, n_rep=n_rep, seed=seed)).to_csv(f, index=False)
        if verbose:
            print(f"[{i + 1}/{len(sessions)}] {r.monkey} {r.date} done")
    out = pd.concat([pd.read_csv(f, dtype={"date": str}) for f in sorted(parts.glob(f"*_{tag}.csv"))], ignore_index=True)
    out.to_csv(out_dir / f"{tag}.csv", index=False)
    return out


# ════════════════════════════════════════════════════════════
# 02c: navigation-start window + 9 windows after fdbk = 10 windows
# ════════════════════════════════════════════════════════════
NAV_START = -1.0   # marker value in the start column for the navigation-start window (0–0.6 s, relative to navigation)
NAV_MIN = 0.6      # R trials with navigation shorter than this have fdbk inside the nav window, so they are excluded from all 10 windows


def run_session_nav(h5_path, nwb_path, monkey, date, n_units=10, n_min=15, n_rep=1000, seed=0, nav_min=NAV_MIN):
    """
    10 windows: [nav start 0–0.6 s] + 9 windows after fdbk (same as 02). s = R vs NR, per role, trial cap as in 02.
    - candidate units: same as 02 (all trials, based on the mean of the 9 post-fdbk windows) → not reselected for the nav window
    - trials: R trials with navigation < nav_min are excluded from all 10 windows (same trials in every window)
    """
    X, s, roles, tr = session_data(h5_path, nwb_path)
    units = main_units(X, s, roles)                                   # same candidates as 02
    counts, offsets, t_start = hd.load_h5_counts(h5_path)
    keep = hd.kept_units(h5_path)
    Xn = sliding_from_fdbk(counts[:, keep], offsets, t_start, np.zeros(len(tr)), starts=(0.0,), width=WIDTH)
    nav = tr["h5_fdbk_from_nav"].to_numpy()
    s2 = s.copy()
    s2[(s == 1) & (nav < nav_min)] = np.nan                            # exclude short R trials (NaN = belongs to neither condition)
    X10 = np.concatenate([Xn, X], axis=0)
    starts10 = np.r_[NAV_START, STARTS]
    rows = timecourse_cells(X10, s2, roles, starts10, n_units, n_min, n_rep, rng=seed, units=units)
    n_excl = int(((s == 1) & (nav < nav_min)).sum())
    for r in rows:
        r.update(monkey=monkey, date=str(date), n_kept_units=X.shape[2], n_R_excluded=n_excl,
                 epoch="nav" if r["start"] == NAV_START else "fdbk")
    return rows


def run_all_nav(sessions, out_dir, n_units=10, n_rep=1000, seed=0, verbose=True, **kw):
    """Save each session to parts/ (resumable) → navfdbk10_N{n}.csv"""
    out_dir = Path(out_dir)
    parts = out_dir / "parts"
    parts.mkdir(parents=True, exist_ok=True)
    for i, r in enumerate(sessions.itertuples()):
        f = parts / f"{r.monkey}_{r.date}_N{n_units}.csv"
        if f.exists():
            continue
        rows = run_session_nav(r.h5_path, r.nwb_path, r.monkey, r.date, n_units=n_units, n_rep=n_rep, seed=seed, **kw)
        pd.DataFrame(rows).to_csv(f, index=False)
        if verbose:
            print(f"[{i + 1}/{len(sessions)}] {r.monkey} {r.date} done")
    out = pd.concat([pd.read_csv(f, dtype={"date": str}) for f in sorted(parts.glob(f"*_N{n_units}.csv"))],
                    ignore_index=True)
    out.to_csv(out_dir / f"navfdbk10_N{n_units}.csv", index=False)
    return out
