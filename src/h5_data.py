"""
h5_data.py — reader for the continuous binned data from the team lead (navigation start → fdbk + 3 s)

File layout (one h5 per session)
- spike_counts      (all bins, unit) int16, missing = -1  ← bins of all trials concatenated
- trial_bin_offsets (n_trial + 1,)  rows of trial i = [offsets[i], offsets[i+1])
- bin_start_from_navigation_start_s  bin start times (relative to navigation start); trial i uses only the first n_bins[i]
- trials/*  trial_num, actor_agent, navigation_start_time, navigation_stop_time, fdbk_time, n_bins ...
- units/*   unit_id, original_cluster_id, quality(good/mua), unit_name
- windows: 100 ms wide, stepped by 10 ms (root attrs bin_width_s, bin_step_s)
"""
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

_DATA = Path(__file__).resolve().parents[3] / "data"   # code/submit/src → project/data
# Find the folder even if its name changes (12/2: replaced by the ..._feedback_corrected version). If several match, take the most recent
_cands = sorted(_DATA.glob("navigation_to_fdbk_plus_3s_binned_*"), key=lambda p: p.stat().st_mtime)
H5_DIR = _cands[-1] if _cands else _DATA / "navigation_to_fdbk_plus_3s_binned_100ms_step_10ms_47_sessions"


def _s(x):
    return x.decode() if isinstance(x, bytes) else x


def list_h5(h5_dir=None):
    """Summary table of h5 sessions: path, monkey, date, n_trials, n_units."""
    h5_dir = Path(h5_dir) if h5_dir else H5_DIR
    rows = []
    for p in sorted(h5_dir.glob("sub-*/*_binned.h5")):
        with h5py.File(p, "r") as f:
            rows.append(dict(path=str(p), monkey=_s(f.attrs["subject_id"]), date=_s(f.attrs["session_id"]),
                             n_trials=f["trials/id"].shape[0], n_units=f["spike_counts"].shape[1]))
    return pd.DataFrame(rows)


def load_h5_trials(path):
    """Trial table (h5-side info only). fdbk_from_nav = fdbk_time − navigation_start_time."""
    with h5py.File(path, "r") as f:
        g = f["trials"]
        df = pd.DataFrame({k: g[k][()] for k in g.keys()})
    df["fdbk_from_nav"] = df["fdbk_time"] - df["navigation_start_time"]
    return df


def load_h5_units(path):
    with h5py.File(path, "r") as f:
        g = f["units"]
        df = pd.DataFrame({k: [_s(v) for v in g[k][()]] for k in g.keys()})
    return df


def load_h5_counts(path):
    """
    Returns
    -------
    counts  : (all bins, unit) float, missing (-1) as NaN
    offsets : (n_trial + 1,)
    t_start : (max number of bins,) bin start times (relative to navigation start, s)
    """
    with h5py.File(path, "r") as f:
        counts = f["spike_counts"][()].astype(float)
        offsets = f["trial_bin_offsets"][()]
        t_start = f["bin_start_from_navigation_start_s"][()]
    counts[counts < 0] = np.nan
    return counts, offsets, t_start


def window_from_fdbk(path, t0, t1):
    """
    Spike counts in [t0, t1) relative to fdbk, per trial (trial, unit).
    The 100 ms windows overlap in 10 ms steps, so only non-overlapping windows are summed:
    every 100 ms, starting from the window closest to fdbk + t0.
    NaN if a window start is out of range or missing.
    """
    counts, offsets, t_start = load_h5_counts(path)
    tr = load_h5_trials(path)
    n_win = int(round((t1 - t0) / 0.1))
    out = np.full((len(tr), counts.shape[1]), np.nan)
    for i, (a, b, fb) in enumerate(zip(offsets[:-1], offsets[1:], tr["fdbk_from_nav"])):
        ts = t_start[: b - a]
        targets = fb + t0 + 0.1 * np.arange(n_win)
        idx = np.searchsorted(ts, targets - 0.005)
        if np.any(idx >= len(ts)) or np.any(np.abs(ts[np.clip(idx, 0, len(ts) - 1)] - targets) > 0.006):
            continue
        out[i] = counts[a + idx].sum(axis=0)
    return out


def join_nwb_trials(h5_path, nwb_path):
    """
    h5 trial table + NWB trial table (acc_data.load_trials: reward, history, is_actor, congruent ...).
    1:1 merge on trial_num. h5-side columns get the h5_ prefix. Row order = h5 trial order (= trial_bin_offsets order).
    Checked in notebook 13: in all 47 shared sessions, trial count · trial_num · actor (h5 actor_agent = NWB player) match.
    """
    import acc_data as ad
    ht = load_h5_trials(h5_path)
    nt = ad.load_trials(nwb_path)
    out = ht.add_prefix("h5_").merge(nt, left_on="h5_trial_num", right_on="trial_num", how="left",
                                      validate="one_to_one")
    assert len(out) == len(ht)
    return out


def unit_trial_counts(path):
    """
    Total spike count per unit for each trial (trial, unit).
    Of the 100 ms windows overlapping at 10 ms steps, only non-overlapping ones (every 10th) are summed → the whole span from navigation start to fdbk + 3 s.
    If any value is missing (−1 → NaN), that trial·unit is NaN.
    """
    counts, offsets, _ = load_h5_counts(path)
    out = np.full((len(offsets) - 1, counts.shape[1]), np.nan)
    for i, (a, b) in enumerate(zip(offsets[:-1], offsets[1:])):
        out[i] = counts[a:b:10].sum(axis=0)
    return out


def presence_ratio(path, block_s=60.0):
    """
    Per-unit presence ratio = fraction of time blocks with at least one spike (a spike-sorting quality metric; Allen Institute default threshold > 0.9).
    The h5 holds only trial spans (navigation start to fdbk + 3 s), so the session is split into blocks of block_s seconds
    and only blocks containing at least one trial span are counted. A block whose trials sum to 0 spikes counts as 'absent'.

    Returns: DataFrame (in unit order): unit_id, quality, presence_ratio, n_blocks, mean_spikes_per_trial
    """
    tr = load_h5_trials(path)
    tc = unit_trial_counts(path)
    t = tr["navigation_start_time"].to_numpy()
    block = np.floor((t - t.min()) / block_s).astype(int)
    blocks = np.unique(block)
    per_block = np.array([np.nansum(tc[block == b], axis=0) for b in blocks])   # (block, unit)
    u = load_h5_units(path)
    return pd.DataFrame(dict(unit_id=u["unit_id"], quality=u["quality"],
                             presence_ratio=(per_block > 0).mean(axis=0),
                             n_blocks=len(blocks), mean_spikes_per_trial=np.nanmean(tc, axis=0)))


# ════════════════════════════════════════════════════════════
# Selecting what to analyze (criteria set in 01_h5_explore)
# ════════════════════════════════════════════════════════════
EXCLUDE_SESSIONS = (("Offenbach", "20221223"),)   # recording coverage unknown (recording_coverage all −1)
PR_MIN = 0.9                                        # presence ratio threshold (Allen Institute default)


def analysis_sessions():
    """Sessions to analyze: shared by h5 ∩ NWB, minus excluded sessions. DataFrame(h5_path, nwb_path, monkey, date)."""
    import acc_data as ad
    h, s = list_h5(), ad.list_sessions()
    m = h.merge(s[["monkey", "date", "path"]].rename(columns={"path": "nwb_path"}), on=["monkey", "date"])
    m = m[[(r.monkey, r.date) not in EXCLUDE_SESSIONS for r in m.itertuples()]]
    return m.rename(columns={"path": "h5_path"})[["h5_path", "nwb_path", "monkey", "date"]].reset_index(drop=True)


def kept_units(h5_path, pr_min=PR_MIN, block_s=60.0):
    """Column indices (in spike_counts) of units with presence ratio ≥ pr_min. Only units held throughout the session."""
    pr = presence_ratio(h5_path, block_s=block_s)
    return np.flatnonzero(pr["presence_ratio"].to_numpy() >= pr_min)
