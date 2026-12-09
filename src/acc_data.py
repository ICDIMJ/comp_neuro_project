"""
acc_data.py — DANDI 001435 (Chen et al. 2026) shared loader for the ACC data

Functions for reading the data the same way in every notebook.
Use them from a notebook like this:

    import sys; sys.path.insert(0, "../src")
    import acc_data as ad
    sessions = ad.list_sessions()
    trials = ad.load_trials(sessions.loc[0, "path"])
    data, t = ad.load_aligned(sessions.loc[0, "path"], event="fdbk")
"""

from pathlib import Path

import h5py
import numpy as np
import pandas as pd

# ── Paths ──────────────────────────────────────────────────────
# This file: Project/code/src/acc_data.py → data: Project/data/001435
PROJECT_DIR = Path(__file__).resolve().parents[3]   # code/submit/src → project/
DATA_DIR = PROJECT_DIR / "data" / "001435"

# ── agent index per monkey ──────────────────────────────────────
# Following the authors' code (jazlab/RC_SR_NV_SBY_MJ_2025): Offenbach = 0, Lalo = 1
# If the trial table's player value equals this index, that monkey is the actor
AGENT_IDX = {"Offenbach": 0, "Lalo": 1}


def _decode(arr):
    """Convert a bytes array read from HDF5 into a string array."""
    if arr.dtype.kind in ("O", "S"):
        return np.array([x.decode() if isinstance(x, bytes) else x for x in arr])
    return arr


def list_sessions(data_dir=None):
    """
    Return a summary table of all NWB sessions.

    Returns
    -------
    DataFrame: path, monkey, agent_idx, date, n_trials, n_units, has_aligned
    """
    data_dir = Path(data_dir) if data_dir is not None else DATA_DIR
    rows = []
    for path in sorted(data_dir.glob("sub-*/*.nwb")):
        monkey = path.parent.name.replace("sub-", "")          # 'Lalo' / 'Offenbach'
        date = path.stem.split("_ses-")[1][:8]                  # 'YYYYMMDD'
        with h5py.File(path, "r") as f:
            n_trials = f["intervals/trials/id"].shape[0]
            has_aligned = "processing/ecephys/fdbk" in f        # whether the aligned arrays exist
            n_units = (f["processing/ecephys/fdbk/data"].shape[2]
                       if has_aligned else np.nan)
        rows.append(dict(path=str(path), monkey=monkey,
                         agent_idx=AGENT_IDX[monkey], date=date,
                         n_trials=n_trials, n_units=n_units,
                         has_aligned=has_aligned))
    return pd.DataFrame(rows)


def load_trials(path):
    """
    Return one session's trial table as a DataFrame, with extra columns for analysis.

    Added columns
    -------
    is_actor  : whether this file's monkey is the actor on that trial (player == agent_idx)
    congruent : whether both monkeys chose the same arena (choice_a0 == choice_a1)
    """
    path = Path(path)
    monkey = path.parent.name.replace("sub-", "")
    with h5py.File(path, "r") as f:
        g = f["intervals/trials"]
        df = pd.DataFrame({k: _decode(g[k][()]) for k in g.keys()})
    df["is_actor"] = df["player"] == AGENT_IDX[monkey]
    df["congruent"] = df["choice_a0"] == df["choice_a1"]
    return df


def load_aligned(path, event="fdbk"):
    """
    Return the binned spike array aligned to an event.

    Parameters
    ----------
    event : 'fdbk' (outcome time) or 'choice' (choice time)

    Returns
    -------
    data : ndarray (trial, time bin, unit) — spike count per 100 ms bin
    t    : ndarray (time bin,) — start time of each bin (s, relative to the event, -3.0 to 2.9)

    Note: choice-aligned data reflect 'a choice informed by the previous trial's outcome', so
          as in the authors' code, choice activity on trial n must be labeled with trial n-1's labels.
    """
    with h5py.File(path, "r") as f:
        g = f[f"processing/ecephys/{event}"]
        data = g["data"][()]
        t = np.round(g["event_timestamps"][()], 3)
    return data, t
