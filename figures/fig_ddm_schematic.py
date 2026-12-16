#!/usr/bin/env python
"""Schematic of the fitted diffusion process, from the HSSM posterior
(hssm_beta_simple, the model reported in Figure 3). Bounds at -a and +a,
zero at the midpoint, start at z of the way up. Negative drift accumulates
toward the low-risk option, matching Figure 3F."""
import numpy as np, pandas as pd, glob, os, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path

R0 = '${WOF_WORK}'
OUT = Path(R0 + '/wof_revision/derivatives/fig_ddm_schematic')
if not str(OUT.resolve()).startswith(R0):
    raise SystemExit('refusing to write outside ' + R0)
OUT.mkdir(parents=True, exist_ok=True)

par = pd.read_csv(R0 + '/wof_revision/derivatives/ddm_bounded_t/'
                  'hssm_beta_boundedt_summary.csv', index_col=0)['mean'].to_dict()
a, v0, dv, t0, z = (par['a_Intercept'], par['v_Intercept'],
                    par['v_highly_imbalanced'], par['t'], par['z'])
lo, hi = -a, a
x0 = lo + z * (hi - lo)
print('a=%.3f  separation=%.3f  v(67/33)=%.3f  v(90/10)=%.3f  t=%.3f  z=%.3f  start=%.3f'
      % (a, hi - lo, v0, v0 + dv, t0, z, x0))

B = ('${WOF_SOURCE}'
     + '/wof/analysis/striatum_only_revisedSept2026/beta_band/'
       'subject_specific_epochs/*_striatum_betaband_epochs.csv')
subs = sorted({os.path.basename(f).split('_')[0] for f in glob.glob(B)})
tt = pd.read_csv(R0 + '/wof_revision/derivatives/trial_table/trial_table.csv')
tt = tt[tt.subject.isin(subs)]
tt = tt[tt.session == tt.groupby('subject').session.transform('min')]
tt = tt[tt.risk != 'neutral']
obs = {'67/33': tt[tt.wheel.str.startswith('thirds')].decision_time.dropna(),
       '90/10': tt[tt.wheel.str.startswith('unbal')].decision_time.dropna()}

XCAP = float(np.percentile(tt.decision_time.dropna(), 95))
print('axis capped at 95th pct of observed decision times: %.2f s' % XCAP)
DT = 0.001
rng = np.random.default_rng(7)

def walk(v, cap=6.0):
    x = [x0]
    for _ in range(int(cap / DT)):
        x.append(x[-1] + v * DT + rng.normal(0, np.sqrt(DT)))
        if x[-1] >= hi or x[-1] <= lo:
            break
    return np.array(x)

for lab, v in [('67/33', v0), ('90/10', v0 + dv)]:
    sim = [len(walk(v)) * DT + t0 for _ in range(600)]
    print('%s  simulated mean %.3f median %.3f  |  observed mean %.3f median %.3f'
          % (lab, np.mean(sim), np.median(sim),
             obs[lab].mean(), obs[lab].median()))

GREEN, PURPLE = '#2e8b74', '#7b4f9d'
rng = np.random.default_rng(7)
fig, ax = plt.subplots(figsize=(7.4, 4.2))
span = hi - lo
tend = 0.0
ax.axvspan(0, t0, color='0.89', lw=0, zorder=0)

for v, col, lab in [(v0, GREEN, '67/33'), (v0 + dv, PURPLE, '90/10')]:
    for _ in range(18):
        x = walk(v, cap=XCAP)
        tv_ = t0 + np.arange(len(x)) * DT
        tend = max(tend, tv_[-1])
        ax.plot(tv_, x, color=col, lw=.55, alpha=.34)
    ad = 1.0
    for _lw, _c in [(4.6, 'k'), (2.4, col)]:
        ax.annotate('', xy=(t0 + ad, x0 + v * ad), xytext=(t0, x0),
                    arrowprops=dict(arrowstyle='-|>', lw=_lw, color=_c,
                                    mutation_scale=17, shrinkA=0, shrinkB=0))
    ax.plot([], [], color=col, lw=2.4, label='%s   drift v = %.2f' % (lab, v))

Rx = t0 + XCAP
ax.axhline(hi, color='k', lw=1.7); ax.axhline(lo, color='k', lw=1.7)
ax.axhline(0, color='0.75', lw=.7)
ax.plot([0, t0], [x0, x0], color='0.45', lw=1.2, ls=':')
ax.scatter([t0], [x0], s=22, color='0.25', zorder=5)
ax.text(Rx + 0.02, hi, '  RISKY', va='center', fontsize=9, weight='bold')
ax.text(Rx + 0.02, lo, '  SAFE', va='center', fontsize=9, weight='bold')
ax.text(Rx + 0.02, 0, '  no bias', va='center', fontsize=7.5, color='0.55')
ax.annotate('starting point\nz = %.2f' % z, xy=(t0, x0),
            xytext=(t0 + 0.10, x0 + 0.20 * span), fontsize=7.5, color='0.3',
            arrowprops=dict(arrowstyle='-', lw=.7, color='0.5'))
ax.text(t0 / 2, hi + 0.08 * span, 'non-decision time\n%.2f s' % t0,
        ha='center', va='bottom', fontsize=7.5, color='0.35')
ax.set_yticks([lo, 0, hi])
ax.set_yticklabels(['%.2f' % lo, '0', '%.2f' % hi])
ax.set(xlabel='Time from option onset (s)',
       ylabel='Accumulated evidence (model units)',
       xlim=(0, Rx + 0.62), ylim=(lo - 0.10 * span, hi + 0.28 * span))
ax.legend(loc='upper right', fontsize=8, frameon=False)
ax.spines[['top', 'right']].set_visible(False)
fig.tight_layout()
for e in ('pdf', 'png'):
    fig.savefig(OUT / ('fig_ddm_schematic.' + e), dpi=300)
print('wrote', OUT / 'fig_ddm_schematic.pdf')
