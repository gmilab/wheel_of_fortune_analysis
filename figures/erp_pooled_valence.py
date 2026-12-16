#!/usr/bin/env python
"""Evoked response: losses against wins, pooled across risk levels.

The intended flow opens Section 2 with the evoked response, which at
that point in the narrative should show valence only, before the risk
breakdown is introduced.  That test has never been run: every evoked test so
far is within a risk level.  Uses the cached subject means, so no refiltering
and no new extraction.  Writes only under ${WOF_WORK}/.
"""
import os, sys
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy import stats

ROOT = '${WOF_WORK}'
B    = os.path.join(ROOT, 'wof_revision', 'derivatives')
OUT  = os.path.join(B, 'erp_pooled_valence')
if not os.path.realpath(OUT).startswith(ROOT + os.sep):
    sys.exit('refusing to write outside ' + ROOT)
os.makedirs(OUT, exist_ok=True)

S = pd.read_csv(os.path.join(B, 'fig2_erp_all_cond',
                             'erp_all_cond_subject_means.csv'))
LOSS = ['low_lose', 'high_lose', 'neutral_lose']
WIN  = ['low_win', 'high_win', 'neutral_win']
S['side'] = np.where(S.condition.isin(LOSS), 'loss',
                     np.where(S.condition.isin(WIN), 'win', 'other'))
S = S[S.side != 'other']
WINDOWS = [('pre', -0.5, 0.0), ('post', 0.0, 0.5)]
TLIM = (-0.5, 1.0)

lines = ['Evoked response, losses against wins pooled across risk levels',
         '=' * 64, '', '%d participants' % S.subject.nunique(), '']

for name, lo, hi in WINDOWS:
    w = S[S.time.between(lo, hi)]
    # trial-weighted: sum of trial sums over sum of trial counts
    tw = (w.groupby(['subject', 'side'])[['sum', 'count']].sum()
          .assign(m=lambda x: x['sum'] / x['count'])['m'].unstack())
    # condition-averaged: mean of the three condition means
    ca = (w.groupby(['subject', 'condition'])['m'].mean()
          .reset_index())
    ca['side'] = np.where(ca.condition.isin(LOSS), 'loss', 'win')
    ca = ca.groupby(['subject', 'side'])['m'].mean().unstack()
    lines.append('-' * 64)
    lines.append('%s window (%.2f to %.2f s)' % (name, lo, hi))
    for lab, tab in [('trial-weighted', tw), ('condition-averaged', ca)]:
        t_ = tab.dropna()
        d = t_['loss'] - t_['win']
        tt, pt = stats.ttest_1samp(d, 0)
        W, pw = stats.wilcoxon(d)
        lines.append('  %-18s loss %+6.2f  win %+6.2f  diff %+6.2f uV, n=%d'
                     % (lab, t_['loss'].mean(), t_['win'].mean(), d.mean(),
                        len(d)))
        lines.append('                     t(%d) = %+5.2f, p = %.4f;  '
                     'Wilcoxon W = %g, p = %.4f;  %d of %d positive'
                     % (len(d) - 1, tt, pt, W, pw, int((d > 0).sum()), len(d)))
    lines.append('')

# figure: pooled traces on panel A's time axis
fig, a = plt.subplots(figsize=(4.6, 3.4))
for side, col, lab in [('loss', '#d7301f', 'Loss'), ('win', '#2c7fb8', 'Win')]:
    s = S[(S.side == side) & S.time.between(*TLIM)]
    tw = (s.groupby(['subject', 'time'])[['sum', 'count']].sum()
          .assign(m=lambda x: x['sum'] / x['count'])['m'])
    p = tw.unstack(level=0)
    m, se = p.mean(1).values, p.sem(1).values
    a.plot(p.index.values, m, color=col, lw=1.6, label='%s (n=%d)'
           % (lab, p.shape[1]))
    a.fill_between(p.index.values, m - se, m + se, color=col, alpha=.18, lw=0)
a.axhline(0, color='k', lw=.6)
a.axvline(0, color='k', lw=.8, ls='--')
a.set(xlabel='Time from outcome (s)', ylabel='Amplitude (µV)', xlim=TLIM)
a.set_title('Evoked response, losses against wins', fontsize=9, loc='left')
a.legend(fontsize=7.5, frameon=False, loc='upper left')
for s_ in ('top', 'right'):
    a.spines[s_].set_visible(False)
fig.tight_layout()
for e in ('pdf', 'png'):
    fig.savefig(os.path.join(OUT, 'erp_pooled_valence.' + e),
                dpi=300 if e == 'png' else None)

txt = '\n'.join(lines)
print(txt)
with open(os.path.join(OUT, 'summary.txt'), 'w') as fh:
    fh.write(txt + '\n')
print('wrote summary.txt and erp_pooled_valence.{pdf,png} in %s' % OUT)
