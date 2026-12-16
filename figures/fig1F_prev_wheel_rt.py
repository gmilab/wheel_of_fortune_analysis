#!/usr/bin/env python
"""Fit the model behind Figure 1F, which was annotated by hand.

Reproduces panel F's grouping exactly: first session per participant, the
ventral striatal subset, wtype from the wheel name, previous wheel derived
before any dropping, all trial types included.  Then fits the three-level
comparison against a balanced reference that the panel and the Results
sentence both describe.

Run with the shared lab environment (needs pymer4):
  ${WOF_PYTHON}/miniconda3/envs/seeg_analysis/bin/python fig1F_prev_wheel_rt.py
"""
import os, sys, glob
import numpy as np, pandas as pd
from pymer4.models import Lmer

ROOT = '${WOF_WORK}'
B    = os.path.join(ROOT, 'wof_revision', 'derivatives')
OUT  = os.path.join(B, 'fig1F_prev_wheel_rt')
if not os.path.realpath(OUT).startswith(ROOT + os.sep):
    sys.exit('refusing to write outside ' + ROOT)
os.makedirs(OUT, exist_ok=True)

d = pd.read_csv(os.path.join(B, 'trial_table', 'trial_table.csv'))
d = d[d.session == d.groupby('subject').session.transform('min')]
d['wtype'] = np.where(d.wheel.astype(str).str.startswith('5050'), 'balanced',
             np.where(d.wheel.astype(str).str.startswith('thirds'),
                      'mild', 'steep'))
VS = sorted({os.path.basename(f).split('_')[0] for f in glob.glob(
    '${WOF_SOURCE}/wof/analysis/striatum_only_revisedSept2026/'
    'beta_band/subject_specific_epochs/*_striatum_betaband_epochs.csv')})
d = d[d.subject.astype(str).isin(VS)]

r = d.sort_values(['subject', 'session', 'trial']).copy()
r['prev'] = r.groupby(['subject', 'session'])['wtype'].shift(1)
r = r.dropna(subset=['prev', 'decision_time'])
r['trial_c'] = r.trial - r.trial.mean()
r['lrt'] = np.log(r.decision_time.clip(lower=0.05))

lines = ['Figure 1F: reaction time by the preceding wheel', '=' * 58, '',
         'participants %d | trials %d' % (r.subject.nunique(), len(r)), '',
         'Per-participant means, as plotted in the panel:']
g = r.groupby(['subject', 'prev'])['decision_time'].mean().unstack()
for k in ['balanced', 'mild', 'steep']:
    if k in g.columns:
        v = g[k].dropna()
        lines.append('  after %-9s n=%2d  mean %.3f s  sem %.3f'
                     % (k, len(v), v.mean(), v.sem()))
lines += ['', 'Raw difference, steep minus balanced: %+.3f s'
          % (g['steep'].mean() - g['balanced'].mean()), '']

SPECS = [('decision_time ~ prev + trial_c + (1|subject)',
          'RAW seconds, three levels vs balanced, trial-adjusted'),
         ('decision_time ~ prev + (1|subject)',
          'RAW seconds, three levels vs balanced, unadjusted'),
         ('lrt ~ prev + trial_c + (1|subject)',
          'LOG rt, three levels vs balanced, trial-adjusted')]

for f, label in SPECS:
    lines += ['=' * 58, label, f, '']
    try:
        m = Lmer(f, data=r)
        m.fit(factors={'prev': ['balanced', 'mild', 'steep']},
              summarize=False)
        lines.append(m.coefs.round(4).to_string())
    except Exception as e:
        lines.append('FAILED: %s' % e)
    lines.append('')

txt = '\n'.join(lines)
print(txt)
with open(os.path.join(OUT, 'summary.txt'), 'w') as fh:
    fh.write(txt + '\n')
print('\nwritten: %s' % os.path.join(OUT, 'summary.txt'))
