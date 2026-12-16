#!/usr/bin/env python
"""
Sensitivity of the main results to excluding particular participants
====================================================================
Reruns the fast (windowed / trial-level) version of each main analysis with
and without a chosen set of participants, and prints them side by side.
Time-resolved cluster analyses are not rerun (hours each); the windowed
versions over the manuscript's -200 to +200 ms window stand in for them.

Default exclusion: P01 and P02. Pass others as arguments:
  python sensitivity_exclusion.py P01 P02 P04

Reads only. Prints results; writes nothing.
"""

import contextlib
import glob
import io
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from pymer4.models import Lmer
import os as _os, sys as _sys
_r = _os.path.dirname(_os.path.abspath(__file__))
while not _os.path.exists(_os.path.join(_r, 'config.py')) \
        and _r != _os.path.dirname(_r):
    _r = _os.path.dirname(_r)
_sys.path.insert(0, _r)
from config import SENSITIVITY_DEFAULT


TRIAL_TABLE = ('${WOF_WORK}/wof_revision/derivatives/trial_table/'
               'trial_table.csv')
ENVELOPES = ('${WOF_WORK}/wof_revision/derivatives/'
             'r2_3_parametric_v3/envelopes_with_trials.csv')
PROCESSED_DIR = '${WOF_SOURCE}/wof/analysis/subject_specific'
WINDOW = (-0.2, 0.2)
RISK_OUTCOMES = ['low_lose', 'low_win', 'high_lose', 'high_win']


def fit(formula, data, term, family='gaussian'):
    try:
        with contextlib.redirect_stdout(io.StringIO()), \
             contextlib.redirect_stderr(io.StringIO()):
            m = Lmer(formula, data=data, family=family)
            m.fit(summarize=False)
            s = m.summary()
        if term not in s.index:
            # categorical contrasts get a level suffix; take the first non-intercept
            term = [t for t in s.index if t != '(Intercept)'][0]
        r = s.loc[term]
        eff = r['OR'] if family == 'binomial' else r['Estimate']
        return eff, float(r['P-val'])
    except Exception:
        return np.nan, np.nan


def stars(p):
    if np.isnan(p):
        return ''
    return '***' if p < .001 else '**' if p < .01 else '*' if p < .05 else ''


def main():
    exclude = sys.argv[1:] or SENSITIVITY_DEFAULT

    eeg = [s for s in os.listdir(PROCESSED_DIR)
           if glob.glob(os.path.join(PROCESSED_DIR, s, '*',
                                     '*_wof_annotated-raw.fif'))]
    tt = pd.read_csv(TRIAL_TABLE)
    tt = tt[tt.subject.isin(eeg)]
    tt = tt[tt.session == tt.groupby('subject').session.transform('min')]
    tt = tt.sort_values(['subject', 'session', 'trial'])
    g = tt.groupby(['subject', 'session'])
    tt['prev_won'] = g.won.shift(1)
    tt['prev_risk'] = g.risk.shift(1)

    env = pd.read_csv(ENVELOPES)
    env = env[(env.family == 'outcome') & (env.time >= WINDOW[0])
              & (env.time < WINDOW[1])]
    env = (env.groupby(['subject', 'session', 'trial', 'condition'])
              .envelope.mean().reset_index(name='y'))
    ne = env.merge(tt, on=['subject', 'session', 'trial'], how='inner')

    def run(excl):
        out = {}
        e = ne[~ne.subject.isin(excl)]
        t = tt[~tt.subject.isin(excl)]

        # --- R2.2 condition contrasts (windowed)
        for a, b in [('low_lose', 'high_lose'), ('low_lose', 'low_win'),
                     ('low_lose', 'high_win')]:
            d = e[e.condition.isin([a, b])].copy()
            d['is_a'] = (d.condition == a).astype(int)
            out[f'R2.2  {a} vs {b}'] = fit('y ~ is_a + (1|subject)', d, 'is_a')

        # --- R2.3 parametric (windowed, neutral excluded)
        r = e[e.condition.isin(RISK_OUTCOMES)]
        for lab, f, term, sub in [
            ('R2.3  foregone reward', 'y ~ reward_foregone + (1|subject)',
             'reward_foregone', r),
            ('R2.3  foregone, losses only', 'y ~ reward_foregone + (1|subject)',
             'reward_foregone', r[r.won == 0]),
            ('R2.3  counterfactual RPE', 'y ~ rpe_counterfactual + (1|subject)',
             'rpe_counterfactual', r),
            ('R2.3  conventional RPE', 'y ~ rpe_conventional + (1|subject)',
             'rpe_conventional', r),
            ('R2.3  obtained reward', 'y ~ reward_received + chosen_ev + (1|subject)',
             'reward_received', r),
            ('R2.3  expected value', 'y ~ reward_received + chosen_ev + (1|subject)',
             'chosen_ev', r)]:
            out[lab] = fit(f, sub, term)

        # --- R2.5 / R2.6 behaviour (trial-level logistic)
        imb = t[t.risk != 'neutral'].dropna(subset=['prev_won'])
        out['R2.5  prev outcome (OR)'] = fit(
            'chose_high_risk ~ prev_won + (1|subject)', imb, 'prev_won',
            'binomial')
        h = imb[imb.prev_risk.isin(['low', 'high'])].copy()
        h['prev_high'] = (h.prev_risk == 'high').astype(int)
        out['R2.6  win-stay interaction (OR)'] = fit(
            'chose_high_risk ~ prev_won * prev_high + (1|subject)', h,
            'prev_won:prev_high', 'binomial')

        # --- LMEM on proportions, per panel
        for pr in ['high', 'low']:
            a = (h[h.prev_risk == pr]
                 .groupby(['subject', 'prev_won']).chose_high_risk.mean()
                 .reset_index(name='P'))
            out[f'Fig1{"E" if pr == "high" else "F"}  LMEM on proportions, after {pr}'] = \
                fit('P ~ prev_won + (1|subject)', a, 'prev_won')

        # --- individual differences
        rows = []
        for s, gs in e.groupby('subject'):
            lo = gs[(gs.won == 0) & (gs.risk != 'neutral')].dropna(
                subset=['reward_foregone'])
            if len(lo) >= 8 and lo.reward_foregone.nunique() >= 2:
                rows.append((np.polyfit(lo.reward_foregone, lo.y, 1)[0],
                             t[(t.subject == s) & (t.risk != 'neutral')]
                             .chose_high_risk.mean()))
        if len(rows) >= 5:
            rho, p = spearmanr(*zip(*rows))
            out['Indiv diff  cf-sensitivity vs risk (rho)'] = (rho, p)
        out['_n'] = e.subject.nunique()
        return out

    full, excl = run([]), run(exclude)

    print(f'Excluding: {", ".join(exclude)}')
    print(f'Participants: {full["_n"]} -> {excl["_n"]}')
    print()
    print(f'{"analysis":44s} {"all":>20s}   {"excluded":>20s}   change')
    print('-' * 100)
    for k in full:
        if k == '_n':
            continue
        (e1, p1), (e2, p2) = full[k], excl.get(k, (np.nan, np.nan))
        s1, s2 = stars(p1), stars(p2)
        flag = ''
        if (p1 < .05) != (p2 < .05):
            flag = '  <-- SIGNIFICANCE CHANGES'
        print(f'{k:44s} {e1:+8.3f} p={p1:.3f}{s1:3s}   '
              f'{e2:+8.3f} p={p2:.3f}{s2:3s}{flag}')


if __name__ == '__main__':
    main()
