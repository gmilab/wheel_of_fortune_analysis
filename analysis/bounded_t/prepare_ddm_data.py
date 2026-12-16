#!/usr/bin/env python
"""
One prepared trial table for every DDM analysis downstream.

Reproduces ddm_hssm_beta_simple.py's preparation exactly (BETA_DIR glob,
spinner filter, -0.12 to 0 window, trial = epoch // 3 + 1, first session only,
risk != neutral, RT >= 0.2, within-subject z-scoring of beta) and adds the
previous-trial regressors.

NOTE ON THE OUTCOME COLUMN. The trial table's 'outcome' column is 1 or 2 and
encodes which wheel segment came up, not win versus loss: won == (selection ==
outcome). The win/loss indicator is 'won' (0/1), mirrored by 'win_lose'
('win'/'loss'). Anything numeric that is not strictly 0/1 is refused below.

NOTE ON PREVIOUS-TRIAL REGRESSORS. Derived on the FULL trial table before the
risk != neutral and RT filters. A neutral trial is still the predecessor of the
trial after it, so filtering first would redefine "previous trial" as "previous
surviving trial" and manufacture effects out of the exclusion pattern. Never
shifted across a session boundary. Cross-checked against the table's own
'prev_won' column, which is built the same way.
"""
import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd

BETA_DIR = ('${WOF_SOURCE}/wof/analysis/striatum_only_revisedSept2026/'
            'beta_band/subject_specific_epochs')
TRIAL_TABLE = ('${WOF_WORK}/wof_revision/derivatives/trial_table/'
               'trial_table.csv')
PROCESSED_DIR = '${WOF_SOURCE}/wof/analysis/subject_specific'
OUTDIR = '${WOF_WORK}/wof_revision/derivatives/ddm_bounded_t'
MIN_RT = 0.2

NEEDED = ['subject', 'session', 'trial', 'risk', 'decision_time',
          'chose_high_risk', 'wheel', 'won']

# Extra columns carried through for downstream analyses, if present.
CARRY = ['won', 'win_lose', 'prev_won', 'prev_risk_num', 'prev_reward',
         'prev_rpe_counterfactual', 'repeated_colour', 'regret_trial',
         'rpe_counterfactual', 'rpe_conventional', 'reward_foregone',
         'reward_received', 'risk_numeric', 'chose_left', 'risk']


def _out(name):
    real = os.path.realpath(OUTDIR)
    if not real.startswith('${WOF_WORK}/'):
        sys.exit("refusing to write outside the working tree")
    os.makedirs(real, exist_ok=True)
    return os.path.join(real, name)


def load_beta(window):
    rows = []
    files = sorted(glob.glob(os.path.join(
        BETA_DIR, '*_striatum_betaband_epochs.csv')))
    if not files:
        sys.exit('[fatal] no beta epoch files under ' + BETA_DIR)
    for f in files:
        d = pd.read_csv(f)
        d = d[d.condition.astype(str).str.contains('spinner')]
        if d.empty:
            continue
        d = d[(d.time >= window[0]) & (d.time <= window[1])]
        d['trial'] = d.epoch // 3 + 1
        rows.append(d.groupby(['subject', 'session', 'trial'])
                    .amplitude_envelope_normalized.mean().reset_index()
                    .rename(columns={'amplitude_envelope_normalized': 'beta'}))
    print(f'[beta] {len(files)} files, {len(rows)} with spinner epochs')
    return pd.concat(rows, ignore_index=True)


def eeg_subjects():
    return [s for s in os.listdir(PROCESSED_DIR)
            if glob.glob(os.path.join(PROCESSED_DIR, s, '*',
                                      '*_wof_annotated-raw.fif'))]


def read_win(tt, col):
    """Strictly 0/1 numeric, or a win/loss string. Nothing else."""
    o = tt[col]
    if o.dtype.kind in 'biufc':
        vals = set(pd.unique(o.dropna()))
        if not vals <= {0, 1, 0.0, 1.0}:
            sys.exit(f'[fatal] {col!r} is numeric but its values are '
                     f'{sorted(vals)[:8]}, not 0/1. Refusing to guess which '
                     f'means a win.')
        return o.astype(float)
    s = o.astype(str).str.lower()
    w = pd.Series(np.where(s.str.startswith('win'), 1.0,
                  np.where(s.str.startswith('los'), 0.0, np.nan)),
                  index=tt.index)
    if w.isna().any():
        sys.exit(f'[fatal] cannot read win/loss from {col!r}: '
                 f'{sorted(pd.unique(o.dropna()))[:8]}')
    return w


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--win-lo', type=float, default=-0.12)
    ap.add_argument('--outcome-col', default='won')
    args = ap.parse_args()
    window = (args.win_lo, 0.0)

    tt = pd.read_csv(TRIAL_TABLE)
    missing = [c for c in NEEDED if c not in tt.columns]
    if missing:
        sys.exit(f'[fatal] trial table missing {missing}')

    oc = args.outcome_col
    if oc not in tt.columns:
        sys.exit(f'[fatal] --outcome-col {oc!r} is not a column')

    # Guard: 'outcome' encodes the winning segment, not win/loss.
    if {'selection', 'outcome'} <= set(tt.columns):
        agree = (tt.selection == tt.outcome).astype(float)
        m = (agree == read_win(tt, 'won')).mean()
        print(f'[sanity] won == (selection == outcome) on {m:.1%} of rows')

    tt = tt[tt.subject.isin(eeg_subjects())]
    tt = tt[tt.session == tt.groupby('subject').session.transform('min')]
    tt = tt.sort_values(['subject', 'session', 'trial']).reset_index(drop=True)
    print(f'[trials] {len(tt)} rows, {tt.subject.nunique()} subjects after '
          f'subject and session restriction')

    g = tt.groupby(['subject', 'session'], sort=False)
    tt['_win'] = read_win(tt, oc)
    tt['_risky'] = tt.chose_high_risk.astype(float)
    tt['_steep'] = tt.wheel.astype(str).str.startswith('unbal').astype(float)

    tt['prev_outcome'] = g['_win'].shift(1)
    tt['prev_choice'] = g['_risky'].shift(1)
    tt['prev_steep'] = g['_steep'].shift(1)
    tt['trial_index'] = g.cumcount() + 1

    print(f'[prev] {tt.prev_outcome.isna().sum()} first-of-session rows')
    if 'prev_won' in tt.columns:
        both = tt.dropna(subset=['prev_outcome', 'prev_won'])
        agree = (both.prev_outcome == both.prev_won).mean()
        print(f'[check] my prev_outcome matches the table\'s prev_won on '
              f'{agree:.2%} of {len(both)} rows')
        if agree < 0.999:
            print('[check] MISMATCH. stop and tell me before going further.')

    d = tt.merge(load_beta(window), on=['subject', 'session', 'trial'],
                 how='inner')
    print(f'[merge] {len(d)} rows after merging beta')

    d = d[d.risk != 'neutral'].dropna(subset=['beta', 'decision_time'])
    n0 = len(d)
    d = d[d.decision_time >= MIN_RT].copy()
    d['beta_z'] = d.groupby('subject').beta.transform(
        lambda s: (s - s.mean()) / (s.std() if s.std() else 1))

    out = pd.DataFrame({
        'rt': d.decision_time.values,
        'response': np.where(d.chose_high_risk.values == 1, 1, -1),
        'beta_z': d.beta_z.values,
        'highly_imbalanced': d.wheel.str.startswith('unbal').astype(int).values,
        'participant_id': pd.Categorical(d.subject).codes,
        'subject': d.subject.values,
        'session': d.session.values,
        'trial': d.trial.values,
        'trial_index': d.trial_index.values,
        'prev_outcome': d.prev_outcome.values,
        'prev_choice': d.prev_choice.values,
        'prev_steep': d.prev_steep.values,
        'wheel': d.wheel.values,
    })
    for c in CARRY:
        if c in d.columns and c not in out.columns:
            out[c] = d[c].values

    print(f'\n[final] {out.subject.nunique()} participants, {len(out)} trials '
          f'({n0 - len(out)} excluded with RT < {MIN_RT} s)')
    print(f'[final] high-risk choices: {(out.response == 1).mean():.3f}')
    print(f'[final] beta_z {out.beta_z.min():+.2f} to {out.beta_z.max():+.2f}')
    print(f'[final] rt min {out.rt.min():.3f}  median {out.rt.median():.3f}  '
          f'max {out.rt.max():.3f}')
    have = out.dropna(subset=['prev_outcome', 'prev_choice'])
    print(f'[final] {len(have)} trials usable for previous-trial models')
    print(f'[final] prev_outcome mean {out.prev_outcome.mean():.3f}, '
          f'prev_choice mean {out.prev_choice.mean():.3f}, '
          f'prev_steep mean {out.prev_steep.mean():.3f}')

    p = _out('prepared_trials.csv')
    out.to_csv(p, index=False)
    print('\n[saved] ' + p)
    print(f'[check] beta_simple reported 1093 trials. This gives {len(out)}. '
          f'If they differ, stop and tell me.')


if __name__ == '__main__':
    main()
