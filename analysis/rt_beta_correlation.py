#!/usr/bin/env python
"""Correlation between pre-choice beta and reaction time.

Within each participant, then tested across participants, which avoids the
confound of a pooled correlation across people who differ in both measures.
Reported overall and separately for safe and risky choices.  Same trials the
diffusion model was fitted to.  Writes only under ${WOF_WORK}/.
"""
import os, sys
import numpy as np, pandas as pd
from scipy import stats

ROOT = '${WOF_WORK}'
B    = os.path.join(ROOT, 'wof_revision', 'derivatives')
OUT  = os.path.join(B, 'rt_beta_correlation')
if not os.path.realpath(OUT).startswith(ROOT + os.sep):
    sys.exit('refusing to write outside ' + ROOT)
os.makedirs(OUT, exist_ok=True)

d = pd.read_csv(os.path.join(B, 'ddm_bounded_t', 'prepared_trials.csv'))
d['pid'] = d['participant_id'].astype(str)
d['risky'] = (d['response'] == 1).astype(int)
lines = ['Pre-choice beta against reaction time', '=' * 58, '',
         '%d trials, %d participants' % (len(d), d.pid.nunique()), '']


def block(sub, label):
    rows = []
    for pid, g in sub.groupby('pid'):
        g = g.dropna(subset=['beta_z', 'rt'])
        if len(g) < 10:
            continue
        rp, _ = stats.pearsonr(g['beta_z'], g['rt'])
        rs, _ = stats.spearmanr(g['beta_z'], g['rt'])
        rows.append(dict(pid=pid, n=len(g), pearson=rp, spearman=rs))
    P = pd.DataFrame(rows)
    out = ['-' * 58, '%s  (%d participants with at least 10 trials)'
           % (label, len(P)), '']
    for col in ['pearson', 'spearman']:
        v = P[col].dropna()
        t, pt = stats.ttest_1samp(v, 0)
        W, pw = stats.wilcoxon(v)
        out.append('  %-9s median r = %+.3f, mean r = %+.3f, '
                   '%d of %d negative' % (col, v.median(), v.mean(),
                                          int((v < 0).sum()), len(v)))
        out.append('            t(%d) = %+.2f, p = %.4f;  '
                   'Wilcoxon W = %g, p = %.4f'
                   % (len(v) - 1, t, pt, W, pw))
    pooled_r, pooled_p = stats.pearsonr(sub['beta_z'], sub['rt'])
    out += ['  pooled across all trials (confounded by participant): '
            'r = %+.3f, p = %.4f' % (pooled_r, pooled_p), '']
    return out, P


for sub, label in [(d, 'All trials'),
                   (d[d.risky == 0], 'Safe choices only'),
                   (d[d.risky == 1], 'Risky choices only')]:
    out, P = block(sub, label)
    lines += out
    P.to_csv(os.path.join(OUT, 'per_participant_%s.csv'
                          % label.split()[0].lower()), index=False)

txt = '\n'.join(lines)
print(txt)
with open(os.path.join(OUT, 'summary.txt'), 'w') as fh:
    fh.write(txt + '\n')
print('written: %s' % os.path.join(OUT, 'summary.txt'))
