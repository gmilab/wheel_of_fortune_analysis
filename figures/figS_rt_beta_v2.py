# Supplementary control: pre-selection beta against decision time, for low-risk
# and high-risk selections. Statistics are within-participant correlations
# summarised across participants, matching rt_beta_correlation.py; the plotted
# lines are descriptive least-squares fits.
import os
import numpy as np, pandas as pd
from scipy.stats import pearsonr, wilcoxon
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = '${WOF_WORK}'
B = os.path.join(ROOT, 'wof_revision', 'derivatives')
SRC = os.path.join(B, 'ddm_bounded_t', 'prepared_trials.csv')
OUT = os.path.join(B, 'figS_rt_beta_v2')
MIN_TRIALS = 10
STYLE = {'low': ('low-risk', '#2c7fb8'), 'high': ('high-risk', '#d7301f')}

assert OUT.startswith('${WOF_WORK}/'), 'refusing to write outside own tree'
os.makedirs(OUT, exist_ok=True)

d = pd.read_csv(SRC)
d = d[np.isfinite(d.rt) & np.isfinite(d.beta_z)]
print('%d trials, %d participants, risk levels present: %s'
      % (len(d), d.subject.nunique(), sorted(d.risk.unique())))


def summarise(sub, label):
    rs = []
    for s, g in sub.groupby('subject'):
        if len(g) >= MIN_TRIALS and g.rt.std() > 0 and g.beta_z.std() > 0:
            rs.append(pearsonr(g.rt.values, g.beta_z.values)[0])
    rs = np.asarray(rs)
    w, p = wilcoxon(rs)
    print('  %-10s n = %2d participants | median r = %+.3f | '
          'Wilcoxon W = %.0f, p = %.4f'
          % (label, len(rs), np.median(rs), w, p))
    return dict(subset=label, n_participants=int(len(rs)),
                median_r=float(np.median(rs)), mean_r=float(rs.mean()),
                wilcoxon_W=float(w), p=float(p))


rows = [summarise(d, 'all')]
fig, ax = plt.subplots(figsize=(5.2, 4.0))
for k in ('low', 'high'):
    lab, col = STYLE[k]
    s = d[d.risk == k]
    if s.empty:
        continue
    rows.append(summarise(s, lab))
    ax.scatter(s.rt, s.beta_z, s=9, color=col, alpha=.35, edgecolors='none',
               label='%s (%d trials)' % (lab, len(s)))
    b1, b0 = np.polyfit(s.rt.values, s.beta_z.values, 1)
    x0, x1 = np.percentile(s.rt, [1, 99])
    xs = np.linspace(x0, x1, 50)
    ax.plot(xs, b0 + b1 * xs, color=col, lw=2.0)

pd.DataFrame(rows).to_csv(os.path.join(OUT, 'correlations.csv'), index=False)
ax.axhline(0, color='k', lw=.6)
ax.set(xlabel='Decision time (s)',
       ylabel='Pre-selection beta (SD within participant)')
ax.set_xlim(0, np.percentile(d.rt, 99.5))
ax.legend(fontsize=7, frameon=False, loc='upper right')
for sp in ('top', 'right'):
    ax.spines[sp].set_visible(False)
fig.tight_layout()
for e in ('pdf', 'png'):
    fig.savefig(os.path.join(OUT, 'figS_rt_beta_v2.' + e),
                dpi=300 if e == 'png' else None)
print('\nwrote figS_rt_beta_v2.{pdf,png} and correlations.csv in %s' % OUT)
