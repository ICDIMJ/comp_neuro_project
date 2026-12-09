"""
axis_angle.py — 02d: angle between the actor outcome axis and the observer outcome axis in ACC

Design
- axis = mean-difference vector per role, Δμ = mean(R) − mean(NR); units z-scored within each window (the definition closest to TDR's outcome regression coefficient)
- units = same candidates as 02 (tc.main_units): all of the session's candidates, not 10-unit subsets
- windows = 0–0.6 s after navigation start (pre-outcome, control) + 9 windows after fdbk (same as 02c; R trials with nav < 0.6 s are excluded from all windows)
- trials = R and NR counts matched (cap) across the two roles, drawn at random n_rep times and averaged
- angles (signed cos → 0–180°; 90° = independent, 0° = same axis)
    within_actor / within_observer : angle between two Δμ computed from split halves of the same role's trials (angle produced by trial noise alone = baseline)
    between_half : angle between actor Δμ and observer Δμ computed with the same half size (mean of 4 pairs) → fair comparison with the baseline
    between_full : angle between actor Δμ and observer Δμ computed from all trials (the 'raw angle', as in the paper and the RNN section; inflated by noise)
    between_corr : noise-corrected angle = arccos( cos_between_half / sqrt(cos_within_actor · cos_within_observer) )
                   (same principle as Spearman's correction for attenuation; unstable when within cos is small → flagged in the reliable column)
"""
from pathlib import Path

import numpy as np
import pandas as pd

import h5_data as hd
import h5_timecourse as tc

NAV_MIN = 0.6
NAV_START = -1.0


def _cos(a, b):
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return np.nan if na == 0 or nb == 0 else float(a @ b / na / nb)


def _ang(c):
    return float(np.degrees(np.arccos(np.clip(c, -1, 1)))) if np.isfinite(c) else np.nan


def session_windows(h5_path, nwb_path, nav_min=NAV_MIN):
    """X10 (10 windows, trial, kept unit), s (NaN for short R), roles, units (02 candidates), starts10"""
    X, s, roles, tr = tc.session_data(h5_path, nwb_path)
    units = tc.main_units(X, s, roles)
    counts, offsets, t_start = hd.load_h5_counts(h5_path)
    keep = hd.kept_units(h5_path)
    Xn = tc.sliding_from_fdbk(counts[:, keep], offsets, t_start, np.zeros(len(tr)), starts=(0.0,), width=tc.WIDTH)
    nav = tr["h5_fdbk_from_nav"].to_numpy()
    s2 = s.copy()
    s2[(s == 1) & (nav < nav_min)] = np.nan
    return np.concatenate([Xn, X], axis=0), s2, roles, units, np.r_[NAV_START, tc.STARTS]


def window_angles(Z, s, roles, n_rep=100, n_min=10, min_within_cos=0.1, rng=None):
    """One window: Z (trial, unit). Returns a dict (mean angles) or None"""
    rng = np.random.default_rng(rng)
    ok = ~np.isnan(Z).any(axis=1) & ~np.isnan(s)
    Z, s = Z[ok], s[ok]
    act, obs = roles["actor"][ok], roles["observer"][ok]
    sd = Z.std(axis=0)
    Z = (Z[:, sd > 0] - Z[:, sd > 0].mean(axis=0)) / sd[sd > 0]          # z-score (over all trials in the window)
    g = {r: (np.flatnonzero(m & (s == 1)), np.flatnonzero(m & (s == 0))) for r, m in (("actor", act), ("observer", obs))}
    capR = min(len(g["actor"][0]), len(g["observer"][0]))
    capN = min(len(g["actor"][1]), len(g["observer"][1]))
    hR, hN = capR // 2, capN // 2
    if min(hR, hN) < n_min:
        return None
    acc = {k: [] for k in ["wa", "wo", "bh", "bf"]}
    for _ in range(n_rep):
        d = {}
        for r, (iR, iN) in g.items():
            pR, pN = rng.permutation(iR)[:capR], rng.permutation(iN)[:capN]
            d[r] = (Z[pR[:hR]].mean(0) - Z[pN[:hN]].mean(0),                 # half A
                    Z[pR[hR:2 * hR]].mean(0) - Z[pN[hN:2 * hN]].mean(0),      # half B
                    Z[pR].mean(0) - Z[pN].mean(0))                            # all trials
        acc["wa"].append(_cos(d["actor"][0], d["actor"][1]))
        acc["wo"].append(_cos(d["observer"][0], d["observer"][1]))
        acc["bh"].append(np.mean([_cos(d["actor"][i], d["observer"][j]) for i in (0, 1) for j in (0, 1)]))
        acc["bf"].append(_cos(d["actor"][2], d["observer"][2]))
    m = {k: float(np.nanmean(v)) for k, v in acc.items()}
    rel = m["wa"] > min_within_cos and m["wo"] > min_within_cos
    corr = m["bh"] / np.sqrt(m["wa"] * m["wo"]) if rel else np.nan
    return dict(n_units_used=int(Z.shape[1]), cap_R=capR, cap_NR=capN, half_R=hR, half_NR=hN,
                cos_within_actor=m["wa"], cos_within_observer=m["wo"], cos_between_half=m["bh"], cos_between_full=m["bf"],
                within_actor=_ang(m["wa"]), within_observer=_ang(m["wo"]), between_half=_ang(m["bh"]),
                between_full=_ang(m["bf"]), between_corr=_ang(corr), reliable=bool(rel),
                corr_clipped=bool(rel and abs(corr) > 1))


def run_session(h5_path, nwb_path, monkey, date, n_rep=100, seed=0):
    X10, s, roles, units, starts = session_windows(h5_path, nwb_path)
    rows = []
    for k, st in enumerate(starts):
        res = window_angles(X10[k][:, units], s, roles, n_rep=n_rep, rng=seed + k)
        base = dict(monkey=monkey, date=str(date), start=float(st), epoch="nav" if st == NAV_START else "fdbk",
                    n_candidate_units=len(units))
        rows.append({**base, **(res or {"skipped": "too few trials"})})
    return rows


def run_all(sessions, out_dir, n_rep=100, seed=0, verbose=True):
    out_dir = Path(out_dir)
    parts = out_dir / "parts"
    parts.mkdir(parents=True, exist_ok=True)
    for i, r in enumerate(sessions.itertuples()):
        f = parts / f"{r.monkey}_{r.date}.csv"
        if f.exists():
            continue
        pd.DataFrame(run_session(r.h5_path, r.nwb_path, r.monkey, r.date, n_rep, seed)).to_csv(f, index=False)
        if verbose:
            print(f"[{i + 1}/{len(sessions)}] {r.monkey} {r.date} done", flush=True)
    out = pd.concat([pd.read_csv(f, dtype={"date": str}) for f in sorted(parts.glob("*.csv"))], ignore_index=True)
    out.to_csv(out_dir / "axis_angle.csv", index=False)
    return out
