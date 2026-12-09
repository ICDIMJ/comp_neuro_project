"""
rnn_fisher.py — apply the same Fisher information · redundancy computation as 02 · 03 to RNN hidden units

Data (project/data/RNN_synthetic_data/<net>_<monkey>/)
- rates.npz["rates"] : (trial, step 12, unit 128), float16, tanh output (−1 to 1)
- trials.csv         : one row per trial (session, role ±1, win 0/1, has_nwb, split, ...)
- info.json          : network settings (step_labels, noise_std 0.05, alpha 0.2 ...)
- net = "task_optimal_synthetic" (never saw monkey data; the same network is fed the events from each monkey's seat)
        "behavior" (trained separately per monkey; only the 8 split == "test" sessions can be analyzed)

Design (same as ACC 02 · 03; only differences listed)
- s      = win (0 = NR, 1 = R),  role = role column (+1 actor / −1 observer)
- time   = steps instead of 600 ms windows: nav1–3 (before outcome input) · fb1–2 (reward · token-count input) · iti1–4 (no input)
- unit   = units out of 128 with variance > 0 at every step · role · condition (no mean-spike criterion: tanh values can be negative)
- calc   = h5_timecourse.timecourse_cells as is (cap, n_min, mean over n_rep combinations)
- absolute values depend on the injected noise level, so they are not compared directly with ACC (README). Compare roles · steps within a network.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

import h5_timecourse as tc

RNN_DIR = Path(__file__).resolve().parents[3] / "data" / "RNN_synthetic_data"
STEPS = ("nav1", "nav2", "nav3", "fb1", "fb2", "iti1", "iti2", "iti3", "iti4")
POST_STEPS = ("fb1", "fb2", "iti1", "iti2", "iti3", "iti4")
NEXT_STEPS = ("choice1_next", "choice2_next", "choice3_next")   # choice period of the next trial (k+1)
STEPS_NEXT = STEPS + NEXT_STEPS
CURVE_N = (2, 4, 6, 8, 10, 15, 20, 40, 60)


def load_rnn(net, monkey):
    """(rates float16 as is, trials DataFrame, info dict)"""
    d = RNN_DIR / f"{net}_{monkey}"
    rates = np.load(d / "rates.npz")["rates"]
    trials = pd.read_csv(d / "trials.csv", dtype={"session": str})
    info = json.loads((d / "info.json").read_text())
    assert len(rates) == len(trials)
    return rates, trials, info


def acc_sessions(acc_csv):
    """Sessions actually computed (not skipped) in the ACC 02 results: {monkey: [date, ...]}"""
    d = pd.read_csv(acc_csv, dtype={"date": str})
    d = d[d.skipped.isna() | (d.skipped == "")]
    return {m: sorted(g.date.unique()) for m, g in d.groupby("monkey")}


def session_arrays(rates, trials, info, session, steps=STEPS):
    """X (step, trial, unit) float32, s (trial,), roles dict, that session's trials

    If a step name ends in "_next", that step is taken from the next row (trial k+1) of the same session.
    s and roles still come from trial k, and the session's last trial (which has no next trial) is dropped.
    """
    idx = np.flatnonzero(trials.session.values == str(session))
    if any(st.endswith("_next") for st in steps):
        assert np.all(np.diff(idx) == 1) and np.all(np.diff(trials.trial.values[idx]) > 0), "session rows are not contiguous / not in trial order"
        idx = idx[:-1]
    cols = []
    for st in steps:
        nxt = st.endswith("_next")
        k = info["step_labels"].index(st[:-5] if nxt else st)
        cols.append(rates[idx + 1 if nxt else idx, k, :])
    X = np.stack(cols).astype("float32")
    t = trials.iloc[idx]
    s = t.win.to_numpy(dtype=float)
    actor = t.role.to_numpy() == 1
    return X, s, {"actor": actor, "observer": ~actor}, t


def rnn_units(X, s, roles):
    """Units with variance > 0 at every step · role · condition (R, NR)"""
    ok = np.ones(X.shape[2], dtype=bool)
    for m in roles.values():
        for c in (0, 1):
            g = m & (s == c)
            ok &= (X[:, g, :].var(axis=1, ddof=1) > 0).all(axis=0)
    return np.flatnonzero(ok)


def run_session(rates, trials, info, monkey, session, steps=STEPS, n_units=10, n_min=15, n_rep=1000, seed=0):
    X, s, roles, _ = session_arrays(rates, trials, info, session, steps)
    units = rnn_units(X, s, roles)
    rows = tc.timecourse_cells(X, s, roles, starts=np.arange(len(steps)), n_units=n_units, n_min=n_min,
                               n_rep=n_rep, rng=seed, units=units)
    for r in rows:
        r.update(monkey=monkey, date=str(session), step=steps[int(r["start"])])
    return rows


def _run_parts(jobs, out_dir, tag, fn, verbose=True):
    """jobs: [(monkey, session)] → parts/{monkey}_{session}_{tag}.csv, combined into {tag}.csv"""
    out_dir = Path(out_dir)
    parts = out_dir / "parts"
    parts.mkdir(parents=True, exist_ok=True)
    for i, (m, ses) in enumerate(jobs):
        f = parts / f"{m}_{ses}_{tag}.csv"
        if f.exists():
            continue
        pd.DataFrame(fn(m, ses)).to_csv(f, index=False)
        if verbose:
            print(f"[{i + 1}/{len(jobs)}] {m} {ses} done")
    files = [parts / f"{m}_{ses}_{tag}.csv" for m, ses in jobs]
    out = pd.concat([pd.read_csv(f, dtype={"date": str}) for f in files], ignore_index=True)
    out.to_csv(out_dir / f"{tag}.csv", index=False)
    return out


def run_all(data, sessions, out_dir, tag, steps=STEPS, n_units=10, n_rep=1000, seed=0, verbose=True):
    """data: {monkey: (rates, trials, info)},  sessions: {monkey: [session, ...]}"""
    jobs = [(m, ses) for m in sessions for ses in sessions[m]]
    fn = lambda m, ses: run_session(*data[m], m, ses, steps=steps, n_units=n_units, n_rep=n_rep, seed=seed)
    return _run_parts(jobs, out_dir, tag, fn, verbose)


def run_curve_session(rates, trials, info, monkey, session, n_list=CURVE_N, steps=POST_STEPS, n_rep=1000, seed=0):
    """N curve: same candidate units · same sessions at every N, minimum trials per condition = max(15, N + 1)"""
    X, s, roles, _ = session_arrays(rates, trials, info, session, steps)
    units = rnn_units(X, s, roles)
    rows = []
    for n in n_list:
        part = tc.timecourse_cells(X, s, roles, starts=np.arange(len(steps)), n_units=n, n_min=max(15, n + 1),
                                   n_rep=n_rep, rng=seed + n, units=units)
        for r in part:
            r.update(monkey=monkey, date=str(session), step=steps[int(r["start"])])
        rows += part
    return rows


def run_curve_all(data, sessions, out_dir, tag, n_list=CURVE_N, n_rep=1000, seed=0, verbose=True):
    jobs = [(m, ses) for m in sessions for ses in sessions[m]]
    fn = lambda m, ses: run_curve_session(*data[m], m, ses, n_list=n_list, n_rep=n_rep, seed=seed)
    return _run_parts(jobs, out_dir, tag, fn, verbose)


def test_sessions(trials):
    """Sessions the behavior network did not train on (split == "test")"""
    return sorted(trials.loc[trials.split == "test", "session"].unique())
