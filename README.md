# Outcome information and redundancy in ACC — analysis code

## What this code does

We use the ACC recordings from Chen et al. (2026) (two monkeys, Lalo and Offenbach) and ask three questions about the 3 s after feedback:

1. **How much outcome information** (reward R vs no reward NR) does the ACC population carry, and how does it decay over time?
2. **Does it differ between roles?** The *actor* experiences its own outcome; the *observer* watches the partner's outcome and receives no reward.
3. **Is that information redundant?** Redundancy is the information lost because of noise correlations between neurons.

Outcome information is measured with **bias-corrected linear Fisher information** (Kanitscheider et al., 2015), and redundancy as **I_shuffle − I_real** (Liu et al., 2026). The same pipeline is then run on RNN hidden units so the brain and the models can be compared with one metric.

## Data

| Data | Location (under `project/data/`) | Notes |
|---|---|---|
| Neural (h5) | `navigation_to_fdbk_plus_3s_binned_100ms_step_10ms_47_sessions_feedback_corrected/` | 47 sessions (Lalo 19, Offenbach 28), good + MUA units. Each trial runs from navigation start to feedback + 3 s, as 100 ms bins stepped every 10 ms. Trials are stacked in a 2D array (`spike_counts`, bins × units); trial boundaries are in `trial_bin_offsets`. |
| Trial labels (NWB) | `001435/` | Reward, role, congruence and outcome-history labels from the NWB trial table, joined to the h5 by **`trial_num`**. NWB timestamps are not used, because they drift from the h5 clock in some sessions. |
| IBU beliefs | `trialwise_confidence.csv` | Trial-by-trial signed confidence from the team's IBU model (used in 04). |
| Team RNNs | `RNN_synthetic_data/` | Hidden states of the team's first RNNs (`task_optimal_synthetic`, `behavior`); 128 leaky tanh units, 12 steps per trial. |

- Excluded session: Offenbach 20221223 (recording range unclear).
- Units are kept only if their **presence ratio ≥ 0.9** (fraction of 60 s blocks with at least one spike). In the h5, positions that were missing (NaN) in the NWB arrays appear as zeros, so this filter removes units that were lost during the session.
- Sessions with fewer than 10 valid units are skipped. Most analyses therefore use **Lalo 19 and Offenbach 20 sessions**. Notebook 03 needs 20 valid units at every N, so it uses Lalo 16 and Offenbach 16 sessions.

## Folder structure

```
code/submit/
├─ README.md
├─ src/
│  ├─ fisher_info.py      # Core Fisher functions: fisher_bias_corrected, valid_units, unit_combinations, subsampled_capped
│  ├─ h5_data.py          # Read h5, join NWB trial labels, presence ratio, session list
│  ├─ acc_data.py         # Read NWB trial tables (labels only)
│  ├─ h5_timecourse.py    # Sliding windows after feedback; runners for 02, 02b, 02c, 03
│  ├─ axis_angle.py       # Actor vs observer outcome-axis angles (02d)
│  ├─ ibu_confidence.py   # Split trials by prior IBU belief (04)
│  ├─ navfdbk.py          # Navigation-start vs post-feedback state difference (05)
│  └─ rnn_fisher.py       # Same Fisher pipeline on RNN hidden units (06a–06c)
├─ notebooks/             # Run in numerical order (see table below)
└─ results/               # Created when the notebooks run (one subfolder per notebook, csv and png); not tracked in git
```

## Notebooks

| Notebook | Question | Key design |
|---|---|---|
| `01_h5_explore` | What does the data look like? | Structure, trial/unit counts per session, missing data vs NWB, presence ratio, navigation length |
| `02_fisher_timecourse` | Main analysis (Q1–Q3) | Outcome R vs NR, actor vs observer, nine 600 ms windows after feedback |
| `02b_control_navigation` | Is the result driven by navigation time? | R trials split into short / mid / long navigation, each compared with NR |
| `02c_nav_fdbk_timecourse` | When does the role difference appear? | Adds a navigation-start window (0–0.6 s, before the outcome) to the nine feedback windows |
| `02d_outcome_axis_angle` | Do actor and observer share one outcome axis? | Angle between Δμ = mean(R) − mean(NR) for each role, with a split-half noise baseline |
| `03_population_size` | Does information saturate, and does redundancy grow with N? | N = 2–20 neurons, three non-overlapping windows |
| `04_ibu_confidence` | Does prior belief change outcome information? | High vs low confidence in the current choice (IBU), congruent trials only |
| `05_nav_fdbk_diff` | What changes the ACC state between navigation start and feedback? | Separate cells for actor/observer × R/NR; supplementary |
| `06a_rnn_task_optimal` | Does a task-optimal RNN show the same pattern? | Same pipeline on RNN units, same sessions as ACC |
| `06b_rnn_behavior` | Behaviour-trained RNN vs task-optimal RNN | Extends to the next trial's choice; test sessions only |
| `06c_rnn_outcome_memory` | When does the RNN drop the outcome? | Extends to the end of the next trial |

Long runs save one file per session in `results/<notebook>/parts/`. If a run stops, re-running the cell resumes from the last finished session. To start over, delete the `parts/` folder.

## Analysis settings (shared by all notebooks)

| Setting | Value | Reason / reference |
|---|---|---|
| Information | Bias-corrected linear Fisher information, Δs = 1 | Kanitscheider et al. 2015; Liu et al. 2026 (extended to unequal trial counts) |
| Redundancy | I_shuffle − I_real; relative redundancy = (1 − I_real / I_shuffle) × 100 | Liu et al. 2026 (Fig. S15). 0 = independent, > 0 = redundancy, < 0 = synergy |
| Population size | N = 10 (curves: N = 2–20) | Fisher information grows with N, so N is fixed for comparisons |
| Unit subsets | Mean over up to 1,000 unique unit combinations (all combinations if fewer exist) | Liu et al. 2026 |
| Minimum trials | 15 per condition (curves: max(15, N + 1)) | Our choice; the estimator needs T0 + T1 > N + 3 |
| Unit candidates | Presence ratio ≥ 0.9; ≤ 20% missing, variance > 0, mean ≥ 0.1 spikes per 600 ms, averaged over all post-feedback windows | Chosen once per session × role and kept for all windows, so late-responding neurons are not dropped |
| Trial matching | For each condition (R, NR), actor and observer use the same number of trials | Fair comparison between roles |
| Windows | 600 ms, stepped every 300 ms from feedback: [0, 0.6), [0.3, 0.9), …, [2.4, 3.0) s | Same as Chen et al. 2026 |
| Statistics | Per monkey and role; session-level Wilcoxon signed-rank test (one-sided for information > 0, two-sided for differences), reported with k/n (sessions in the same direction) | |
