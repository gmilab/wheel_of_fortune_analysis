#!/usr/bin/env python
"""
Statistics for the foregone-scaling figure
==========================================
The figure claims the VS signal scales with what was MISSED rather than with
reward magnitude generally. Panel C alone cannot support that: it has only 46
large-win trials, so a non-significant slope there is not evidence of no
effect. The claim needs the comparison itself.

All models are linear mixed-effects models on the mean envelope over the
manuscript window (-200 to +200 ms), participant as a random intercept.

  1. THE INTERACTION - does the slope on amount differ between losses and wins?
       y ~ amount_z * won + (1|subject)
     where amount is the foregone reward on losses and the obtained reward on
     wins. The amount:won term is the test behind the figure's title.

  2. SIMPLE SLOPES - the effect of amount within each outcome separately.

  3. PANEL B - the paired comparison it shows, with and without the most
     extreme participant, as a mixed model and as a paired test.

  4. PRE-FEEDBACK CHECK - the same scaling in a window BEFORE feedback
     (-1.0 to -0.5 s), beyond the filter's temporal spread. A null there
     argues the effect is not anticipatory.

  ${WOF_PYTHON}/miniconda3/envs/seeg_analysis/bin/python stats_foregone_scaling.py
"""

import contextlib
import io
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon, ttest_rel
from pymer4.models import Lmer

ENVELOPES = ('${WOF_WORK}/wof_revision/derivatives/'
             'r2_3_parametric_v3/envelopes_with_trials.csv')
TRIAL_TABLE = ('${WOF_WORK}/wof_revision/derivatives/trial_table/'
               'trial_table.csv')
OUTDIR = '${WOF_WORK}/wof_revision/derivatives/r2_3_mirror'
RISK_OUTCOMES = ['low_lose', 'low_win', 'high_lose', 'high_win']
WINDOW = (-0.2, 0.2)
PRE_WINDOW = (-1.0, -0.5)

LINES = []


def say(s=''):
    print(s, flush=True)
    LINES.append(s)


def fit(formula, data, terms):
    try:
        with contextlib.redirect_stdout(io.StringIO()), \
             contextlib.redirect_stderr(io.StringIO()):
            m = Lmer(formula, data=data)
            m.fit(summarize=False)
            s = m.summary()
    except Exception as exc:
        say(f'    FAILED: {str(exc)[:90]}')
        return
    for t in terms:
        if t not in s.index:
            say(f'    {t}: not in model')
            continue
        r = s.loc[t]
        say(f'    {t:22s} b = {r["Estimate"]:+.4f} '
            f'[{r["2.5_ci"]:+.4f}, {r["97.5_ci"]:+.4f}], '
            f't({r["DF"]:.0f}) = {r["T-stat"]:+.2f}, p = {r["P-val"]:.4f}')


def window_means(e, lo, hi):
    w = e[(e.time >= lo) & (e.time < hi)]
    keys = ['subject', 'session', 'trial', 'won', 'reward_foregone',
            'reward_received']
    return w.groupby(keys)['envelope'].mean().reset_index(name='y')


def main():
    e = pd.read_csv(ENVELOPES)
    tt = pd.read_csv(TRIAL_TABLE)
    need = ['subject', 'session', 'trial', 'reward_foregone',
            'reward_received', 'won']
    drop = [c for c in need[3:] if c in e.columns]
    e = e.drop(columns=drop).merge(tt[need],
                                   on=['subject', 'session', 'trial'],
                                   how='inner')
    e = e[(e.family == 'outcome') & e.condition.isin(RISK_OUTCOMES)]

    d = window_means(e, *WINDOW)
    # amount = what was at stake on that trial: missed on losses, won on wins
    d['amount'] = np.where(d.won == 0, d.reward_foregone, d.reward_received)
    d['amount_z'] = (d.amount - d.amount.mean()) / d.amount.std()

    say('Statistics for the foregone-scaling figure')
    say('=' * 70)
    say(f'{d.subject.nunique()} participants, {len(d)} trials '
        f'({int((d.won == 0).sum())} losses, {int((d.won == 1).sum())} wins), '
        f'window {WINDOW[0]} to {WINDOW[1]} s')

    say('\n1. INTERACTION  does the slope on amount differ by outcome?')
    say('   y ~ amount_z * won + (1|subject)')
    fit('y ~ amount_z * won + (1|subject)', d,
        ['amount_z', 'won', 'amount_z:won'])
    say('   (amount_z:won is the test behind the figure title; a credible')
    say('    negative value means the scaling is weaker on wins)')

    say('\n2. SIMPLE SLOPES  effect of amount within each outcome')
    for w, lab in [(0, 'losses (amount missed)'), (1, 'wins (amount won)')]:
        sub = d[d.won == w]
        say(f'   {lab}, n = {len(sub)}')
        fit('y ~ amount_z + (1|subject)', sub, ['amount_z'])

    say('\n3. PANEL B  smallest vs largest amount missed, per participant')
    lo = d[d.won == 0]
    cut_lo, cut_hi = lo.amount.min(), lo.amount.max()
    sm = lo[lo.amount == cut_lo]
    lg = lo[lo.amount == cut_hi]
    per = (pd.concat([sm.assign(grp='small'), lg.assign(grp='large')])
           .groupby(['subject', 'grp']).y.mean().unstack().dropna())
    say(f'   smallest = {cut_lo:.0f} points, largest = {cut_hi:.0f}; '
        f'{len(per)} participants have both')
    say(f'   means: small {per["small"].mean():+.3f}, '
        f'large {per["large"].mean():+.3f}')
    t = ttest_rel(per['large'], per['small'])
    w_ = wilcoxon(per['large'], per['small'])
    say(f'   paired t({len(per)-1}) = {t.statistic:+.2f}, p = {t.pvalue:.4f}; '
        f'Wilcoxon p = {w_.pvalue:.4f}')
    say(f'   participants higher for the larger miss: '
        f'{int((per["large"] > per["small"]).sum())}/{len(per)}')
    # trial-level version, which is what a mixed model should be doing
    tl = pd.concat([sm, lg])
    tl['large'] = (tl.amount == cut_hi).astype(int)
    say('   trial-level: y ~ large + (1|subject)')
    fit('y ~ large + (1|subject)', tl, ['large'])
    # drop the most extreme participant
    outlier = (per['large'] - per['small']).abs().idxmax()
    say(f'   excluding the most extreme participant ({outlier}):')
    fit('y ~ large + (1|subject)', tl[tl.subject != outlier], ['large'])

    say('\n4. PRE-FEEDBACK CHECK  same scaling before the outcome is shown')
    say(f'   window {PRE_WINDOW[0]} to {PRE_WINDOW[1]} s, losses only')
    p = window_means(e, *PRE_WINDOW)
    p = p[p.won == 0]
    p['amount_z'] = (p.reward_foregone - p.reward_foregone.mean()) / \
        p.reward_foregone.std()
    fit('y ~ amount_z + (1|subject)', p, ['amount_z'])
    say('   (a null here argues the effect is not anticipatory; the filter')
    say('    spreads energy about +/- 0.25 s, so this window is clear of it)')

    real = os.path.realpath(OUTDIR)
    if not real.startswith('${WOF_WORK}/'):
        sys.exit('refusing to write outside Adrian\'s tree')
    os.makedirs(real, exist_ok=True)
    with open(os.path.join(real, 'foregone_scaling_stats.txt'), 'w') as f:
        f.write('\n'.join(LINES))
    say(f'\nWritten to {real}/foregone_scaling_stats.txt')


if __name__ == '__main__':
    main()
