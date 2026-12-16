import os
import pandas as pd
import matplotlib
matplotlib.use('Agg')
matplotlib.rcParams['pdf.fonttype'] = 42
matplotlib.rcParams['axes.unicode_minus'] = False
import matplotlib.pyplot as plt
import os as _os, sys as _sys
_r = _os.path.dirname(_os.path.abspath(__file__))
while not _os.path.exists(_os.path.join(_r, 'config.py')) \
        and _r != _os.path.dirname(_r):
    _r = _os.path.dirname(_r)
_sys.path.insert(0, _r)
from config import NO_VS_RECORDING


TT = '${WOF_WORK}/wof_revision/derivatives/trial_table/trial_table.csv'
CURVE = ('${WOF_WORK}/wof_revision/derivatives/ddm_battery_time/'
         'boundary_curve.csv')
OUT = '${WOF_WORK}/wof_revision/derivatives/fig1'
assert os.path.realpath(OUT).startswith('${WOF_WORK}/')
os.makedirs(OUT, exist_ok=True)
BLUE, RED, INK = '#1f4e79', '#c0504d', '#444444'

if not os.path.exists(CURVE):
    raise SystemExit('missing %s -- run export_boundary.py first' % CURVE)

d = pd.read_csv(TT)
d = d[d.groupby('subject').session.transform('min') == d.session]
d = d[~d.subject.astype(str).str.contains(NO_VS_RECORDING)]
risk = d[d.risk != 'neutral'].copy()
bc = pd.read_csv(CURVE)
print('trials %d  participants %d  curve rows %d'
      % (len(risk), risk.subject.nunique(), len(bc)))

fig, (a, b) = plt.subplots(2, 1, figsize=(7.6, 4.4), sharex=True,
                           gridspec_kw={'height_ratios': [1.0, 0.75]})

r4 = risk.copy()
rt = r4.pivot_table(index='trial', columns='subject', values='decision_time')
rt = rt.sort_index()
m = rt.mean(1).rolling(9, center=True, min_periods=3).mean()
s = rt.sem(1).rolling(9, center=True, min_periods=3).mean()
a.plot(rt.index, m, color=BLUE, lw=1.8)
a.fill_between(rt.index, m - s, m + s, color=BLUE, alpha=.2, lw=0)
a.set_ylabel('Reaction time (s)')
a.tick_params(axis='y', colors=BLUE)
a.yaxis.label.set_color(BLUE)

a2 = a.twinx()
r4['bin'] = ((r4.trial - 1) // 10) * 10 + 5
pr = r4.groupby(['subject', 'bin'])['chose_high_risk'].mean().unstack()
a2.errorbar(pr.columns, pr.mean(), yerr=pr.sem(), fmt='-o', color=RED,
            lw=1.6, ms=4, capsize=3)
a2.set_ylabel('Proportion high-risk')
a2.tick_params(axis='y', colors=RED)
a2.yaxis.label.set_color(RED)
a.set_title('Decisions get faster and riskier across the session',
            fontsize=9, loc='left')

b.plot(bc.trial, bc.a, color=INK, lw=1.8)
b.fill_between(bc.trial, bc.lo, bc.hi, color=INK, alpha=.18, lw=0)
b.set_xlabel('Trial')
b.set_ylabel('Decision boundary')
b.set_title('The decision boundary falls over the same period',
            fontsize=9, loc='left')

for q in (a, a2, b):
    q.spines['top'].set_visible(False)
b.spines['right'].set_visible(False)
b.set_xlim(rt.index.min(), rt.index.max())

fig.tight_layout()
for ext in ('pdf', 'png'):
    fig.savefig('%s/fig1E_session_with_boundary.%s' % (OUT, ext), dpi=300,
                bbox_inches='tight')
print('boundary %.3f at trial 1, %.3f at trial 100'
      % (bc.a.iloc[0], bc.a.iloc[-1]))
print('wrote %s/fig1E_session_with_boundary.pdf and .png' % OUT)
