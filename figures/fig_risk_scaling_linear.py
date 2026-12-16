#!/usr/bin/env python
"""Pre-choice beta against risk taken, on the true risk scale.

The categorical version (fig_risk_scaling.py) puts the four levels in equal
bins, which hides the fact that the steep wheel spans 170 points and the mild
one 60. On the true scale the question becomes whether the two wheels scale at
the same rate per point of risk.

Tested here two ways:
  beta_z ~ risk_numeric * highly_imbalanced   - is the slope interaction null?
  beta_z ~ risk_numeric, within each wheel    - the two slopes with intervals

If the slopes match, the choice-by-wheel interaction reported by the binary
coding is a consequence of the wheels offering different magnitudes, not a
difference in sensitivity.

Writes to its own directory. fig_risk_scaling.py is left untouched.
"""
import os
import numpy as np, pandas as pd
import statsmodels.formula.api as smf
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
matplotlib.rcParams.update({
    'pdf.fonttype': 42, 'ps.fonttype': 42, 'font.size': 10,
    'font.family': 'sans-serif', 'font.sans-serif': ['Arial'],
    'axes.spines.top': False, 'axes.spines.right': False,
    'axes.edgecolor': '#9BA3AF', 'axes.linewidth': 0.8,
})

D = ('${WOF_WORK}/wof_revision/derivatives/ddm_bounded_t/'
     'prepared_trials.csv')
OUT = '${WOF_WORK}/wof_revision/derivatives/fig_risk_scaling_linear'
LEVELS = [-85.0, -30.0, 30.0, 85.0]
MILD, STEEP = '#2e8b74', '#7b4f9d'
os.makedirs(OUT, exist_ok=True)
RNG = np.random.default_rng(0)

d = pd.read_csv(D)
d['risky'] = (d['response'] == 1).astype(int)
d['pid'] = d['participant_id'].astype(str)
d = d.dropna(subset=['beta_z', 'risk_numeric', 'highly_imbalanced',
                     'risky', 'pid']).copy()
d = d[d.risk_numeric.isin(LEVELS)]


def clus(formula, data):
    return smf.ols(formula, data=data).fit(
        cov_type='cluster', cov_kwds={'groups': data['pid']})


print('=== does the per-point slope differ between wheels? ===')
m = clus('beta_z ~ risk_numeric * highly_imbalanced', d)
for t in ['risk_numeric', 'highly_imbalanced',
          'risk_numeric:highly_imbalanced']:
    c = m.conf_int().loc[t]
    print('  %-32s b = %+.5f  [%+.5f, %+.5f]  p = %.4g'
          % (t, m.params[t], c[0], c[1], m.pvalues[t]))

print('\n=== slope within each wheel ===')
slopes = {}
for key, lab in [(0, 'mild  (30 vs 60, spans 60 points)'),
                 (1, 'steep (15 vs 100, spans 170 points)')]:
    s = clus('beta_z ~ risk_numeric', d[d.highly_imbalanced == key])
    c = s.conf_int().loc['risk_numeric']
    slopes[key] = (s.params['risk_numeric'], c[0], c[1],
                   s.pvalues['risk_numeric'])
    print('  %-38s b = %+.5f  [%+.5f, %+.5f]  p = %.4g'
          % (lab, *slopes[key]))

pooled = clus('beta_z ~ risk_numeric + highly_imbalanced', d)
pb = pooled.params['risk_numeric']
pc = pooled.conf_int().loc['risk_numeric']
print('\n  pooled, wheel controlled               b = %+.5f  [%+.5f, %+.5f]'
      '  p = %.4g' % (pb, pc[0], pc[1], pooled.pvalues['risk_numeric']))

cm = clus('beta_z ~ C(risk_numeric) - 1', d)
ciq = cm.conf_int()
cells = []
for L in LEVELS:
    term = 'C(risk_numeric)[%.1f]' % L
    sub = d[d.risk_numeric == L]
    cells.append({'risk_numeric': L, 'mean': cm.params[term],
                  'lo': ciq.loc[term, 0], 'hi': ciq.loc[term, 1],
                  'n_trials': len(sub),
                  'steep': int(sub.highly_imbalanced.iloc[0])})
cells = pd.DataFrame(cells)
print('\n=== cell means ===')
print(cells.round(3).to_string(index=False))

pm = (d.groupby(['pid', 'risk_numeric'])['beta_z']
      .agg(['mean', 'size']).reset_index())

fig, ax = plt.subplots(figsize=(4.0, 3.3))
ax.axhline(0, color='0.85', lw=0.8, zorder=0)

for L in LEVELS:
    s = pm[pm.risk_numeric == L]
    ax.scatter(L + RNG.uniform(-6, 6, len(s)), s['mean'],
               s=6 + 5.0 * s['size'], facecolors='none',
               edgecolors='0.62', linewidths=0.6, zorder=1)

for steep, colour in [(0, MILD), (1, STEEP)]:
    c = cells[cells.steep == steep].sort_values('risk_numeric')
    ax.plot(c.risk_numeric, c['mean'], '-', color=colour, lw=2.0, zorder=2)
    ax.errorbar(c.risk_numeric, c['mean'],
                yerr=[c['mean'] - c['lo'], c['hi'] - c['mean']],
                fmt='o', color=colour, ms=7, lw=1.8, capsize=3, zorder=3)
    for _, r in c.iterrows():
        ax.annotate('n=%d' % r.n_trials, (r.risk_numeric, r.hi),
                    textcoords='offset points', xytext=(0, 6),
                    ha='center', fontsize=7.5, color='0.4')

ax.set_xticks(LEVELS)
ax.set_xlabel('Risk taken: chosen minus unchosen amount (points)')
ax.set_ylabel('Pre-choice beta (within-participant SD)')
ax.annotate('slope per point\nmild  %+.4f\nsteep %+.4f\npooled %+.4f, p = %.0e'
            % (slopes[0][0], slopes[1][0], pb,
               pooled.pvalues['risk_numeric']),
            xy=(0.03, 0.05), xycoords='axes fraction', fontsize=7.5,
            color='0.25', ha='left', va='bottom')
ax.legend(handles=[Line2D([], [], color=MILD, marker='o', label='mild wheel'),
                   Line2D([], [], color=STEEP, marker='o', label='steep wheel'),
                   Line2D([], [], color='0.62', marker='o', ls='none',
                          mfc='none', label='participants, size = trials')],
          fontsize=7, frameon=False, loc='upper right')

fig.tight_layout()
for e in ('pdf', 'png'):
    fig.savefig(os.path.join(OUT, 'fig_risk_scaling_linear.' + e),
                dpi=300 if e == 'png' else None)
cells.to_csv(os.path.join(OUT, 'cells.csv'), index=False)
pd.DataFrame([{'wheel': k, 'b': v[0], 'lo': v[1], 'hi': v[2], 'p': v[3]}
              for k, v in slopes.items()]).to_csv(
    os.path.join(OUT, 'within_wheel_slopes.csv'), index=False)
print('\nwrote fig_risk_scaling_linear.{pdf,png}, cells.csv and '
      'within_wheel_slopes.csv in', OUT)
