"""
ibu_confidence.py — split trials by the IBU pre-outcome belief and compare ACC outcome information (R vs NR) (notebook 04)

Belief (data/trialwise_confidence.csv, IBU output from the team lead)
- signed_confidence(n) = belief, after seeing outcome n, that "the current choice should be switched", −1 to 1 (positive = toward switch)
  (matches notebook 08's switch evidence −current_choice · belief_post passed through tanh(x/2): median difference 0)
- prior_switch(n) = current_choice(n) · current_choice(n−1) · signed_confidence(n−1)
  = belief, before seeing outcome n, that the current choice "should be switched" (sign flipped if the choice was switched; the hazard correction is omitted since it does not change the ranking)

Design (same as 02; only differences listed)
- congruent trials only, each role separately
- split at the median prior_switch per session × role: expect_R (≤ median) / expect_NR (> median)
- R and NR counts each matched to the smaller of the two groups (this happens automatically when both groups are passed to timecourse_cells)
- candidate units same as 02 (main_units over all actor · observer trials)
"""
from pathlib import Path

import numpy as np
import pandas as pd

import h5_timecourse as tc

CONF_CSV = Path(__file__).resolve().parents[3] / "data" / "trialwise_confidence.csv"
GROUPS = ("expect_R", "expect_NR")


def load_prior_belief(path=CONF_CSV):
    """prior_switch per subject · date · trial_num (NaN on a session's first trial)"""
    c = pd.read_csv(path, usecols=["source_file", "subject", "trial_num", "role", "current_choice",
                                   "reward", "congruent", "signed_confidence"])
    c["date"] = c.source_file.str.extract(r"/(\d{8})/")[0]
    c = c.drop(columns="source_file").sort_values(["subject", "date", "trial_num"]).reset_index(drop=True)
    g = c.groupby(["subject", "date"])
    c["prior_switch"] = c.current_choice * g.current_choice.shift(1) * g.signed_confidence.shift(1)
    return c


def session_groups(h5_path, nwb_path, monkey, date, belief, split="median"):
    """X, s, roles (same as 02), groups {role: {expect_R, expect_NR}}, matching check values

    split = "median"  : ≤ / > the per-session × role median
            "extremes": extremes only — expect_R = exactly −1 (fully confident), expect_NR = prior_switch > 0 (leaning toward switch); the middle is dropped
    """
    X, s, roles, tr = tc.session_data(h5_path, nwb_path)
    b = belief[(belief.subject == monkey) & (belief.date == str(date))].set_index("trial_num")
    b = b.reindex(tr.trial_num.to_numpy())
    pr = b.prior_switch.to_numpy(float)
    ok = np.isfinite(pr)
    chk = dict(matched=float(ok.mean()),
               reward_agree=float((b.reward.to_numpy()[ok] == s[ok]).mean()),
               congruent_agree=float((b.congruent.to_numpy(bool)[ok] == tr.congruent.to_numpy(bool)[ok]).mean()),
               role_agree=float(((b.role.to_numpy()[ok] == "Actor") == roles["actor"][ok]).mean()))
    cong = tr.congruent.to_numpy(bool) & ok
    groups, med = {}, {}
    for role, m in roles.items():
        sel = m & cong
        med[role] = float(np.median(pr[sel]))
        if split == "median":
            groups[role] = {"expect_R": sel & (pr <= med[role]), "expect_NR": sel & (pr > med[role])}
        elif split == "extremes":
            groups[role] = {"expect_R": sel & (pr <= -1 + 1e-9), "expect_NR": sel & (pr > 0)}
        else:
            raise ValueError(split)
    return X, s, roles, groups, chk, med


def run_session(h5_path, nwb_path, monkey, date, belief, n_units=10, n_min=15, n_rep=1000, seed=0, split="median"):
    X, s, roles, groups, chk, med = session_groups(h5_path, nwb_path, monkey, date, belief, split)
    units = tc.main_units(X, s, roles)                    # same candidate units as 02
    rows = []
    for k, (role, g) in enumerate(groups.items()):
        for r in tc.timecourse_cells(X, s, g, n_units=n_units, n_min=n_min, n_rep=n_rep, rng=seed + k, units=units):
            r["group"] = r.pop("role")
            r.update(role=role, monkey=monkey, date=str(date), median_prior=med[role], split=split,
                     **{f"chk_{a}": v for a, v in chk.items()})
            rows.append(r)
    return rows


def run_all(sessions, belief, out_dir, n_units=10, n_rep=1000, seed=0, verbose=True, split="median"):
    """Save each session to parts/ (resumable) → ibu_conf_N{n}.csv (if split="extremes": parts_extremes/, ibu_conf_extremes_N{n}.csv)"""
    out_dir = Path(out_dir)
    tag = "" if split == "median" else f"_{split}"
    parts = out_dir / f"parts{tag}"
    parts.mkdir(parents=True, exist_ok=True)
    for i, r in enumerate(sessions.itertuples()):
        f = parts / f"{r.monkey}_{r.date}_N{n_units}.csv"
        if f.exists():
            continue
        pd.DataFrame(run_session(r.h5_path, r.nwb_path, r.monkey, r.date, belief,
                                 n_units=n_units, n_rep=n_rep, seed=seed, split=split)).to_csv(f, index=False)
        if verbose:
            print(f"[{i + 1}/{len(sessions)}] {r.monkey} {r.date} done")
    out = pd.concat([pd.read_csv(f, dtype={"date": str}) for f in sorted(parts.glob(f"*_N{n_units}.csv"))],
                    ignore_index=True)
    out.to_csv(out_dir / f"ibu_conf{tag}_N{n_units}.csv", index=False)
    return out
