#!/usr/bin/env python
"""
R2 minor comments — outlier robustness and age effects
======================================================
Two of Reviewer 2's minor comments:

  "The regret-related results in Fig 2B, along with many more, seem to be
   driven by only a few outlier-like participants ... it may still be worth
   trying to address outlier concerns, or at least acknowledge them as a
   limitation."

  "Was age controlled for in the analyses and/or were there any age effects in
   the behavioural or neural findings?"

WHAT THIS DOES
--------------
1. LEAVE-ONE-PARTICIPANT-OUT. The main outcome contrasts are refitted with
   each participant dropped in turn. If the effect survives every exclusion,
   it is not carried by any single participant. The range of p-values across
   exclusions is the answer to the reviewer, and the per-participant
   contribution (how much dropping them shifts the estimate) identifies any
   influential case.

2. AGE. Age is added as a covariate to the same models, and tested as a
   between-participant predictor of effect size. Age is taken from the
   demographics file if available; otherwise supply it with --ages.

Both use the windowed measure from the pre-specified -200 to +200 ms window,
so they are directly comparable with the R2.2 response, and condition labels
come from the behavioural record.

READ/WRITE POLICY
-----------------
Reads the source data tree; writes ONLY under ${WOF_WORK}/.

Run on gmi-c02:
  ${WOF_PYTHON}/miniconda3/envs/seeg_analysis/bin/python r2_minor_outliers_age.py

Adrian Aleman, September 2026
"""

import os
import sys
import glob
import argparse
import contextlib
import io
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from scipy.stats import spearmanr, pearsonr
from pymer4.models import Lmer

# ---------------------------------------------------------------------------

ENVELOPES = ('${WOF_WORK}/wof_revision/derivatives/r2_2_lmer_v2/'
             'envelopes.csv')
TRIAL_TABLE = ('${WOF_WORK}/wof_revision/derivatives/trial_table/'
               'trial_table.csv')
DEMOGRAPHICS_CANDIDATES = [
    '${WOF_SOURCE}/seeg/metadata/demographics.csv',
    '${WOF_SOURCE}/seeg/metadata/seeg_demographics.csv',
]
OUTDIR = '${WOF_WORK}/wof_revision/derivatives/r2_minor'

WINDOW = (-0.200, 0.200)          # the manuscript's own window
CONTRASTS = [
    ('low_lose_vs_low_win',   'low_lose', 'low_win'),
    ('low_lose_vs_high_lose', 'low_lose', 'high_lose'),
    ('low_lose_vs_high_win',  'low_lose', 'high_win'),
]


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
    with contextlib.redirect_stdout(io.StringIO()), \
         contextlib.redirect_stderr(io.StringIO()):
        m = Lmer(formula, data=df)
        m.fit(summarize=False)
        s = m.summary()
    match = [i for i in s.index if str(i).startswith(term)]
    if not match:
        return None
    r = s.loc[match[0]]
    return {'term': match[0], 'estimate': float(r['Estimate']),
            'ci_lo': float(r['2.5_ci']), 'ci_hi': float(r['97.5_ci']),
            'df': float(r['DF']), 't': float(r['T-stat']),
            'p': float(r['P-val'])}


def find_ages(subjects, override):
    """Age per participant, from a demographics file or the command line."""
    if override:
        pairs = dict(p.split('=') for p in override.split(','))
        return {k: float(v) for k, v in pairs.items()}
    for path in DEMOGRAPHICS_CANDIDATES:
        if not os.path.exists(path):
            continue
        d = pd.read_csv(path)
        idcol = next((c for c in d.columns
                      if c.lower() in ('seeg_id', 'subject', 'id')), None)
        agecol = next((c for c in d.columns if 'age' in c.lower()), None)
        if idcol and agecol:
            print(f'  ages from {path} (columns {idcol}, {agecol})')
            return dict(zip(d[idcol], pd.to_numeric(d[agecol],
                                                    errors='coerce')))
    return {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ages', default=None,
                    help='P01=AGE,P02=AGE,... if no '
                         'demographics file is found')
    args = ap.parse_args()

    outdir = _assert_safe_outdir()
    print(f'Writing : {outdir}')
    print(f'Window  : {WINDOW[0]} to {WINDOW[1]} s (manuscript window)\n')

    env = pd.read_csv(ENVELOPES)
    tt = pd.read_csv(TRIAL_TABLE)[['subject', 'session', 'trial',
                                   'risk', 'win_lose']]
    env['time'] = env['time'].round(6)
    env = env[env['family'] == 'outcome'].merge(
        tt, on=['subject', 'session', 'trial'], how='inner')
    env['condition'] = (env['risk'] + '_' +
                        env['win_lose'].replace({'loss': 'lose'}))

    win = env[(env['time'] >= WINDOW[0]) & (env['time'] < WINDOW[1])]
    tm = (win.groupby(['subject', 'session', 'trial', 'condition'])['envelope']
          .mean().reset_index(name='mean_envelope'))
    print(f'{tm["subject"].nunique()} participants, {len(tm)} trials\n')

    lines = ['R2 minor comments - outlier robustness and age effects',
             '=' * 62, '',
             f'Measure: mean 1-4 Hz envelope, {WINDOW[0]} to {WINDOW[1]} s',
             'Model: mean_envelope ~ condition + (1|subject)',
             'Condition labels from the behavioural record.', '']
    loo_rows, subj_rows = [], []

    # ---------------- leave-one-participant-out ----------------
    print('=' * 62)
    print('LEAVE-ONE-PARTICIPANT-OUT')
    print('=' * 62)
    lines += ['LEAVE-ONE-PARTICIPANT-OUT', '-' * 62]

    for name, ca, cb in CONTRASTS:
        d = tm[tm['condition'].isin([ca, cb])].copy()
        counts = d.groupby(['subject', 'condition']).size().unstack(fill_value=0)
        both = counts[(counts.get(ca, 0) > 0) & (counts.get(cb, 0) > 0)].index
        d = d[d['subject'].isin(both)]
        if len(both) < 5:
            continue

        ref = max(ca, cb)
        flip = (ref == cb)
        full = fit(d, 'mean_envelope ~ condition + (1|subject)', 'condition')
        if full is None:
            continue
        est_full = -full['estimate'] if flip else full['estimate']

        print(f'\n{name}  (full sample: estimate = {est_full:+.3f}, '
              f'p = {full["p"]:.4f}, n = {len(both)})')
        lines.append(f'{name}: full sample estimate = {est_full:+.3f}, '
                     f'p = {full["p"]:.4f}, n = {len(both)}')

        ps, ests = [], []
        for s in both:
            r = fit(d[d['subject'] != s],
                    'mean_envelope ~ condition + (1|subject)', 'condition')
            if r is None:
                continue
            e = -r['estimate'] if flip else r['estimate']
            ps.append(r['p'])
            ests.append(e)
            loo_rows.append({'contrast': name, 'dropped': s,
                             'estimate': e, 'p': r['p'],
                             'delta_estimate': e - est_full})
        ps, ests = np.array(ps), np.array(ests)
        n_sig = int((ps < 0.05).sum())
        msg = (f'  dropping any one participant: p ranges '
               f'{ps.min():.4f} to {ps.max():.4f}; '
               f'significant in {n_sig}/{len(ps)} exclusions; '
               f'estimate ranges {ests.min():+.3f} to {ests.max():+.3f}')
        print(msg)
        lines.append(msg)
        worst = np.argmax(ps)
        msg2 = (f'  most influential: dropping {list(both)[worst]} gives '
                f'p = {ps[worst]:.4f} (estimate {ests[worst]:+.3f})')
        print(msg2)
        lines.append(msg2)
        lines.append('')

        # per-participant effect for the age analysis
        if name == 'low_lose_vs_low_win':
            per = (d.groupby(['subject', 'condition'])['mean_envelope']
                   .mean().unstack())
            per = per.dropna()
            for s in per.index:
                subj_rows.append({'subject': s,
                                  'effect': per.loc[s, ca] - per.loc[s, cb]})

    if loo_rows:
        pd.DataFrame(loo_rows).to_csv(_out('leave_one_out.csv'), index=False)

    # ---------------- age ----------------
    print('\n' + '=' * 62)
    print('AGE')
    print('=' * 62)
    lines += ['AGE', '-' * 62]

    subjects = sorted(tm['subject'].unique())
    ages = find_ages(subjects, args.ages)
    missing = [s for s in subjects if s not in ages or pd.isna(ages.get(s))]
    if missing:
        print(f'  age unavailable for {len(missing)} participants: '
              f'{missing[:5]}{"..." if len(missing) > 5 else ""}')
        print('  supply with --ages "P01=AGE,P02=AGE,..."')
        lines.append(f'  age unavailable for {len(missing)} participants; '
                     f'analysis skipped')
    else:
        tm['age'] = tm['subject'].map(ages)
        for name, ca, cb in CONTRASTS:
            d = tm[tm['condition'].isin([ca, cb])].copy()
            counts = (d.groupby(['subject', 'condition']).size()
                      .unstack(fill_value=0))
            both = counts[(counts.get(ca, 0) > 0) &
                          (counts.get(cb, 0) > 0)].index
            d = d[d['subject'].isin(both)]
            if len(both) < 5:
                continue
            ref = max(ca, cb)
            flip = (ref == cb)
            base = fit(d, 'mean_envelope ~ condition + (1|subject)',
                       'condition')
            cov = fit(d, 'mean_envelope ~ condition + age + (1|subject)',
                      'condition')
            aget = fit(d, 'mean_envelope ~ condition + age + (1|subject)',
                       'age')
            if base is None or cov is None:
                continue
            e0 = -base['estimate'] if flip else base['estimate']
            e1 = -cov['estimate'] if flip else cov['estimate']
            msg = (f'  {name}: condition effect {e0:+.3f} (p = '
                   f'{base["p"]:.4f}) -> {e1:+.3f} (p = {cov["p"]:.4f}) '
                   f'with age covaried')
            print(msg)
            lines.append(msg)
            if aget is not None:
                m2 = (f'      age term: {aget["estimate"]:+.4f}, '
                      f't = {aget["t"]:+.2f}, p = {aget["p"]:.4f}')
                print(m2)
                lines.append(m2)

        # between-participant correlation
        if subj_rows:
            S = pd.DataFrame(subj_rows).drop_duplicates('subject')
            S['age'] = S['subject'].map(ages)
            S = S.dropna()
            if len(S) >= 5:
                r, p = pearsonr(S['age'], S['effect'])
                rho, prho = spearmanr(S['age'], S['effect'])
                msg = (f'  effect size vs age across participants '
                       f'(low_lose - low_win): r = {r:+.3f}, p = {p:.4f}; '
                       f'rho = {rho:+.3f}, p = {prho:.4f}, n = {len(S)}')
                print(msg)
                lines.append(msg)
                S.to_csv(_out('per_subject_effect_age.csv'), index=False)

                plt.figure(figsize=(4, 3.4))
                plt.scatter(S['age'], S['effect'], s=40, color='#c1272d')
                plt.axhline(0, color='0.6', lw=0.8)
                plt.xlabel('Age at surgery (years)')
                plt.ylabel('low-risk loss − low-risk win (z)')
                plt.title(f'r = {r:+.2f}, p = {p:.3f}', fontsize=9)
                plt.tight_layout()
                plt.savefig(_out('effect_vs_age.png'), dpi=300)
                plt.close()

    lines += ['', 'READING THIS', '-' * 62,
              'If the contrast stays significant when any single participant',
              'is removed, it is not carried by one case and the reviewer can',
              'be told so directly. If one exclusion breaks it, that should be',
              'reported rather than concealed.',
              '',
              'For age, the relevant checks are whether the condition effect',
              'survives covarying age, and whether effect size varies with age',
              'across participants. With 12-13 participants spanning 11-18',
              'years, a null age effect is weak evidence of no developmental',
              'variation and should be reported as underpowered rather than as',
              'an absence.']

    with open(_out('summary.txt'), 'w') as f:
        f.write('\n'.join(lines))
    print('\n' + '\n'.join(lines[-12:]))
    print(f'\nWritten to {outdir}')


if __name__ == '__main__':
    main()
