#!/usr/bin/env python
"""Supplementary figure: leave-one-participant-out pre-choice windows.

Draws the 19 windows written by beta_choice_loso.py as a standalone figure,
for the supplement. Writes only under ${WOF_WORK}/.
"""
import os, sys
import pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = '${WOF_WORK}'
B    = os.path.join(ROOT, 'wof_revision', 'derivatives')
OUT  = os.path.join(B, 'figS9_loso_window')
if not os.path.realpath(OUT).startswith(ROOT + os.sep):
    sys.exit('refusing to write outside ' + ROOT)
os.makedirs(OUT, exist_ok=True)

w = pd.read_csv(os.path.join(B, 'beta_choice', 'loso_windows.csv'))
w = w.sort_values('subject').reset_index(drop=True)
print('%d windows, tmin from %.4f to %.4f'
      % (len(w), w.tmin.min(), w.tmin.max()))

BLUE, INK = '#2c7fb8', '#222'
fig, a = plt.subplots(figsize=(4.6, 4.0))
y = range(len(w))
a.barh(list(y), (0.0 - w.tmin).values, left=w.tmin.values, height=0.62,
       color=BLUE, alpha=.85, edgecolor='none')
a.axvline(0, color='k', lw=.9, ls='--')
a.set_yticks(list(y))
a.set_yticklabels([s.replace('SEEG-SK-', '') for s in w.subject], fontsize=7)
a.invert_yaxis()
a.set(xlabel='Time from choice response (s)', ylabel='Held-out participant',
      xlim=(w.tmin.min() - 0.012, 0.012))
a.set_title('Windows selected leave-one-participant-out', fontsize=9,
            loc='left')
for s_ in ('top', 'right'):
    a.spines[s_].set_visible(False)
fig.tight_layout()
for e in ('pdf', 'png'):
    fig.savefig(os.path.join(OUT, 'figS9_loso_window.' + e),
                dpi=300 if e == 'png' else None)
print('wrote figS9_loso_window.{pdf,png} in %s' % OUT)
