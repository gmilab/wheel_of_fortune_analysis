# Supplementary control: 1-4 Hz window-mean power against decision time, for
# the three outcome conditions of the original control panel. One lme4
# model per condition with a participant random intercept.
import os, glob
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pymer4.models import Lmer

ROOT = '${WOF_WORK}'
B = os.path.join(ROOT, 'wof_revision', 'derivatives')
OUT = os.path.join(B, 'figS_rt_lowfreq')
WIN = (-0.2, 0.2)
KEEP = ['low_lose', 'neutral_lose', 'high_win']
STYLE = {'low_lose': ('low-risk loss', '#d7301f'),
         'neutral_lose': ('balanced loss', '#8a8a8a'),
         'high_win': ('high-risk win', '#41b6c4')}

assert OUT.startswith('${WOF_WORK}/'), 'refusing to write outside own tree'
os.makedirs(OUT, exist_ok=True)

acc = []
for ch in pd.read_csv(os.path.join(B, 'r2_2_lmer_v2', 'envelopes.csv'),
                      chunksize=2_000_000):
    ch = ch[ch.condition.isin(KEEP) & ch.time.between(*WIN)]
    if len(ch):
        acc.append(ch.groupby(['subject', 'session', 'trial',
                               'condition'])['envelope'].agg(['sum', 'count']))
T = pd.concat(acc).groupby(level=[0, 1, 2, 3]).sum()
T['v'] = T['sum'] / T['count']
T = T.reset_index()
tt = pd.read_csv(os.path.join(B, 'trial_table', 'trial_table.csv'))
T = T.merge(tt[['subject', 'session', 'trial', 'decision_time']],
            on=['subject', 'session', 'trial'], how='inner')
T = T[np.isfinite(T.decision_time)]
T.to_csv(os.path.join(OUT, 'trials.csv'), index=False)
print('%d trials, %d participants' % (len(T), T.subject.nunique()))

fig, ax = plt.subplots(figsize=(5.2, 4.0))
rows, lines = [], []
for k in KEEP:
    lab, col = STYLE[k]
    s = T[T.condition == k]
    if s.empty:
        continue
    ax.scatter(s.decision_time, s.v, s=9, color=col, alpha=.35,
               edgecolors='none', label='%s (%d trials)' % (lab, len(s)))
    m = Lmer('v ~ decision_time + (1|subject)', data=s)
    m.fit(summarize=False)
    co = m.coefs
    lo_c = [c for c in co.columns if '2.5' in str(c)][0]
    hi_c = [c for c in co.columns if '97.5' in str(c)][0]
    p_c = [c for c in co.columns if 'p-val' in str(c).lower()][0]
    r = co.loc['decision_time']
    b0 = float(co.loc['(Intercept)', 'Estimate'])
    b1 = float(r['Estimate'])
    x0, x1 = np.percentile(s.decision_time, [1, 99])
    xs = np.linspace(x0, x1, 50)
    ax.plot(xs, b0 + b1 * xs, color=col, lw=2.0)
    rows.append(dict(condition=k, label=lab, slope=b1,
                     ci_lo=float(r[lo_c]), ci_hi=float(r[hi_c]),
                     p=float(r[p_c]), n_trials=int(len(s)),
                     n_subjects=int(s.subject.nunique())))
    print('  %-15s slope %+.4f [%+.4f, %+.4f]  p = %.6f  (%d trials, %d participants)'
          % (lab, b1, rows[-1]['ci_lo'], rows[-1]['ci_hi'], rows[-1]['p'],
             rows[-1]['n_trials'], rows[-1]['n_subjects']))

pd.DataFrame(rows).to_csv(os.path.join(OUT, 'slopes.csv'), index=False)
ax.axhline(0, color='k', lw=.6)
ax.set(xlabel='Decision time (s)', ylabel='1-4 Hz envelope, window mean')
ax.set_xlim(0, np.percentile(T.decision_time, 99.5))
ax.legend(fontsize=7, frameon=False, loc='upper right')
for sp in ('top', 'right'):
    ax.spines[sp].set_visible(False)
fig.tight_layout()
for e in ('pdf', 'png'):
    fig.savefig(os.path.join(OUT, 'figS_rt_lowfreq.' + e),
                dpi=300 if e == 'png' else None)
print('\nwrote figS_rt_lowfreq.{pdf,png}, slopes.csv and trials.csv in %s' % OUT)
