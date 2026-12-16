#!/usr/bin/env python
"""
R2.3 — windowed parametric tests over the pre-specified window
==============================================================
The time-resolved version of these analyses (r2_3_parametric_v3.py) fits a
model at each of 97 timepoints and corrects across time. One view is that
this task does not support a time-resolved analysis of the prediction-error
terms: with ~60 imbalanced trials per participant, and fewer once restricted to
losses, the correction is too conservative for the variance available.

This script runs the same models on the MEAN envelope over a fixed window, so
the two can be compared directly.

WHY THIS WINDOW
---------------
Averaging over the window where the effect was found to be significant would
be circular - the window would have been chosen from the data being tested.
The window used here is the one already reported in the manuscript Results,
"-200 to +200 ms from feedback onset", which was published before any of these
analyses were run and is therefore pre-specified with respect to them. Two
further windows are reported as sensitivity checks only.

MODELS (all on the trial-mean envelope, participant as a random intercept)
--------------------------------------------------------------------------
  out_rew_ev       mean_envelope ~ reward_received + chosen_ev
                   R2's stringent test, reported for both terms.
  out_rpe_conv     mean_envelope ~ rpe_conventional
  out_rpe_cf       mean_envelope ~ rpe_counterfactual
  out_foregone     mean_envelope ~ reward_foregone
  loss_foregone    as above, LOSS TRIALS ONLY - the control that decides
                   whether the foregone-reward effect is counterfactual or
                   simply a response to losing
  loss_foregone_ev adds chosen_ev on loss trials only
  sel_ev           mean_envelope ~ chosen_ev, SELECTION-locked

Each model is one test, so no multiple-comparison correction is needed.

READ/WRITE POLICY
-----------------
Reads only Adrian's own cached envelopes and trial table; writes ONLY under
${WOF_WORK}/.

Run on gmi-c02:
  ${WOF_PYTHON}/miniconda3/envs/seeg_analysis/bin/python r2_3_windowed.py

Adrian Aleman, September 2026
"""

import os
import sys
import argparse
import contextlib
import io
import numpy as np
import pandas as pd

from pymer4.models import Lmer

# ---------------------------------------------------------------------------

ENVELOPES = ('${WOF_WORK}/wof_revision/derivatives/'
             'r2_3_parametric_v3/envelopes_with_trials.csv')
TRIAL_TABLE = ('${WOF_WORK}/wof_revision/derivatives/trial_table/'
               'trial_table.csv')
OUTDIR = '${WOF_WORK}/wof_revision/derivatives/r2_3_windowed'

PRIMARY_WINDOW = (-0.200, 0.200)           # from the manuscript Results
SENSITIVITY_WINDOWS = [(0.0, 0.400), (-0.100, 0.300), (-0.300, 0.300)]

# How the per-trial value is summarised within the window. A MEAN is the level
# of the response; a MAX is the largest excursion on that trial. They are
# different quantities and can give different answers - the max is more
# sensitive to single-trial noise, and its scale is set by the extremes rather
# than the typical level. Both are reported so the choice is visible.
STATISTICS = ['mean', 'max']

# (name, event family, formula, term to report, trial subset or None)
MODELS = [
    ('sel_ev',           'selection',
     'mean_envelope ~ chosen_ev + (1|subject)', 'chosen_ev', None),
    ('out_rew_ev',       'outcome',
     'mean_envelope ~ reward_received + chosen_ev + (1|subject)',
     'reward_received', None),
    ('out_rew_ev_EV',    'outcome',
     'mean_envelope ~ reward_received + chosen_ev + (1|subject)',
     'chosen_ev', None),
    ('out_rpe_conv',     'outcome',
     'mean_envelope ~ rpe_conventional + (1|subject)',
     'rpe_conventional', None),
    ('out_rpe_cf',       'outcome',
     'mean_envelope ~ rpe_counterfactual + (1|subject)',
     'rpe_counterfactual', None),
    ('out_foregone',     'outcome',
     'mean_envelope ~ reward_foregone + (1|subject)',
     'reward_foregone', None),
    ('loss_foregone',    'outcome',
     'mean_envelope ~ reward_foregone + (1|subject)',
     'reward_foregone', ('won', 0)),
    ('loss_foregone_ev', 'outcome',
     'mean_envelope ~ reward_foregone + chosen_ev + (1|subject)',
     'reward_foregone', ('won', 0)),
]

REGRESSORS = {
    'sel_ev': ['chosen_ev'],
    'out_rew_ev': ['reward_received', 'chosen_ev'],
    'out_rew_ev_EV': ['reward_received', 'chosen_ev'],
    'out_rpe_conv': ['rpe_conventional'],
    'out_rpe_cf': ['rpe_counterfactual'],
    'out_foregone': ['reward_foregone'],
    'loss_foregone': ['reward_foregone'],
    'loss_foregone_ev': ['reward_foregone', 'chosen_ev'],
}


def _assert_safe_outdir():
    real = os.path.realpath(OUTDIR)
    if not real.startswith('${WOF_WORK}/'):
        sys.exit(f'REFUSING TO RUN: {real} is outside ${WOF_WORK}/')
    os.makedirs(real, exist_ok=True)
    return real


def _out(name):
    path = os.path.realpath(os.path.join(OUTDIR, name))
    if not path.startswith(os.path.realpath(OUTDIR)):
        raise RuntimeError(f'Refusing to write outside OUTDIR: {path}')
    return path


def fit(df, formula, term):
    try:
        with contextlib.redirect_stdout(io.StringIO()), \
             contextlib.redirect_stderr(io.StringIO()):
            m = Lmer(formula, data=df)
            m.fit(summarize=False)
            s = m.summary()
    except Exception as exc:
        return {'error': str(exc)[:80]}
    if term not in s.index:
        return {'error': f'term {term} not in model'}
    r = s.loc[term]
    return {'estimate': float(r['Estimate']),
            'ci_lo': float(r['2.5_ci']), 'ci_hi': float(r['97.5_ci']),
            'se': float(r['SE']), 'df': float(r['DF']),
            't': float(r['T-stat']), 'p': float(r['P-val'])}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--exclude-neutral', action='store_true',
                    help='keep only low/high risk outcomes, dropping the '
                         'balanced (neutral) trials, to match the condition '
                         'filter used in the parallel analysis')
    args = ap.parse_args()

    outdir = _assert_safe_outdir()
    print(f'Writing : {outdir}')
    print(f'Primary window (from the manuscript Results): '
          f'{PRIMARY_WINDOW[0]} to {PRIMARY_WINDOW[1]} s\n')

    if not os.path.exists(ENVELOPES):
        sys.exit(f'Envelope cache not found: {ENVELOPES}\n'
                 'Run r2_3_parametric_v3.py first.')
    env = pd.read_csv(ENVELOPES)
    tt = pd.read_csv(TRIAL_TABLE)
    env['time'] = env['time'].round(6)
    merged = env.merge(tt, on=['subject', 'session', 'trial'], how='inner')
    if args.exclude_neutral:
        before = merged.drop_duplicates(['subject', 'session',
                                         'trial']).shape[0]
        keep = ['low_lose', 'low_win', 'high_lose', 'high_win']
        merged = merged[(merged['family'] != 'outcome') |
                        (merged['condition'].isin(keep))]
        after = merged.drop_duplicates(['subject', 'session',
                                        'trial']).shape[0]
        print(f'Excluding neutral outcomes: {before} -> {after} trials')
    print(f'{merged["subject"].nunique()} participants, '
          f'{merged.drop_duplicates(["subject","session","trial"]).shape[0]} '
          f'trials\n')

    lines = ['R2.3 - windowed parametric tests', '=' * 70, '',
             'Mean envelope over a fixed window, trial level, participant as a',
             'random intercept. One test per model, so no correction needed.',
             'Each model is fitted twice: on the MEAN envelope over the window',
             'and on the MAX. These are different quantities and need not',
             'agree; reporting both makes the choice explicit.',
             f'Primary window {PRIMARY_WINDOW[0]} to {PRIMARY_WINDOW[1]} s, '
             'taken from the manuscript Results and therefore pre-specified',
             'with respect to these analyses.', '']
    rows = []

    for wname, win in ([('PRIMARY', PRIMARY_WINDOW)] +
                       [(f'sensitivity {w[0]} to {w[1]}', w)
                        for w in SENSITIVITY_WINDOWS]):
        header = (f'=== {wname}: {win[0]} to {win[1]} s ==='
                  if wname == 'PRIMARY'
                  else f'--- {wname} s ---')
        print(header)
        lines.append(header)

        sub = merged[(merged['time'] >= win[0]) & (merged['time'] < win[1])]

        for name, fam, formula, term, subset in MODELS:
            d = sub[sub['family'] == fam].copy()
            if subset is not None:
                col, val = subset
                d = d[d[col] == val]
            need = REGRESSORS[name] + ['envelope', 'subject']
            d = d.dropna(subset=[c for c in need if c in d.columns])
            if d.empty:
                print(f'  {name}: no data'); continue

            keys = ['subject', 'session', 'trial'] + REGRESSORS[name]
            for stat in STATISTICS:
                tm = (d.groupby(keys)['envelope'].agg(stat)
                      .reset_index(name='mean_envelope'))
                n_tr, n_su = len(tm), tm['subject'].nunique()

                r = fit(tm, formula, term)
                if 'error' in r:
                    msg = f'  {name:17s} [{stat}] FAILED: {r["error"]}'
                else:
                    msg = (f'  {name:17s} [{stat:4s}] {term:18s} '
                           f'beta = {r["estimate"]:+.4f} '
                           f'[{r["ci_lo"]:+.4f}, {r["ci_hi"]:+.4f}], '
                           f't({r["df"]:.0f}) = {r["t"]:+.2f}, '
                           f'p = {r["p"]:.4f}   ({n_su} part., {n_tr} trials)')
                    rows.append({'window': wname, 'tmin': win[0],
                                 'tmax': win[1], 'statistic': stat,
                                 'model': name, 'term': term, **r,
                                 'n_subjects': n_su, 'n_trials': n_tr})
                print(msg)
                lines.append(msg)
        print()
        lines.append('')

    if rows:
        suffix = '_noneutral' if args.exclude_neutral else ''
        pd.DataFrame(rows).to_csv(
            _out(f'windowed_parametric{suffix}.csv'), index=False)

    lines += ['READING THIS', '-' * 70,
              'Compare against the time-resolved results in',
              'derivatives/r2_3_parametric_v3/summary.txt. Where the windowed',
              'test finds an effect the time-resolved one does not, the',
              'difference is power: averaging over a window is more sensitive',
              'than requiring a sustained cluster across 97 timepoints.',
              '',
              'MEAN vs MAX: a mean describes the level of the response over',
              'the window; a max describes the largest excursion on each trial',
              'and is more sensitive to single-trial noise. Whichever is',
              'reported, it should be the same statistic throughout, and the',
              'window should not be chosen from the data being tested.',
              '',
              'THE ROW THAT DECIDES THE COUNTERFACTUAL QUESTION is still',
              'loss_foregone. out_foregone is confounded with valence because',
              'the foregone reward is zero on every win. If loss_foregone is',
              'null under averaging too, the confound is not a power problem.']

    with open(_out(f'summary{"_noneutral" if args.exclude_neutral else ""}.txt'),
              'w') as f:
        f.write('\n'.join(lines))
    print('\n'.join(lines[-10:]))
    print(f'\nWritten to {outdir}')


if __name__ == '__main__':
    main()
