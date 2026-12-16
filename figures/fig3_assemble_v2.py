#!/usr/bin/env python
# Figure 3 v2: seven panels in the 2, 3, 2 arrangement used in Illustrator.
# Row 1  A t-map        B envelope by choice   C window means by choice
# Row 2  D risk scaling  E drift posterior      F drift across beta
# Row 3  G parameter specificity   H AUC by quintile
# The leave-one-out window panel and the boundary-across-session panel are
# dropped, so everything after B is relettered to match the legend.
import os, sys, glob
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D
from scipy.ndimage import label as nd_label
from fig3_panels_bd import panel_b, panel_d, panel_e
matplotlib.rcParams.update({
    'pdf.fonttype': 42, 'ps.fonttype': 42, 'font.size': 9,
    'font.family': 'sans-serif', 'font.sans-serif': ['Arial'],
    'axes.spines.top': False, 'axes.spines.right': False,
    'axes.edgecolor': '#9BA3AF', 'axes.linewidth': 0.8,
})

ROOT = '${WOF_WORK}'
B = os.path.join(ROOT, 'wof_revision', 'derivatives')
K = '${WOF_SOURCE}/wof/analysis/striatum_only_revisedSept2026'
OUT = os.path.join(B, 'fig3_assembled_v2')
if not os.path.realpath(OUT).startswith(ROOT + os.sep):
    sys.exit('refusing to write outside ' + ROOT)
os.makedirs(OUT, exist_ok=True)
WIN = (-0.12, 0.0)
MILD, STEEP, INK = '#2e8b74', '#7b4f9d', '#1A2238'
BLUE, RED, GREEN = '#4C72B0', '#C44E52', '#55A868'

fig = plt.figure(figsize=(11.69, 11.81))
outer = fig.add_gridspec(3, 1, hspace=0.32, left=0.055, right=0.965,
                         top=0.955, bottom=0.05)
g0 = outer[0].subgridspec(1, 3, wspace=0.30)
g1 = outer[1].subgridspec(1, 3, wspace=0.30)
g2 = outer[2].subgridspec(1, 3, wspace=0.30)
a_t    = fig.add_subplot(g0[0, 0])
a_env  = fig.add_subplot(g0[0, 1])
a_wm   = fig.add_subplot(g0[0, 2])
a_risk = fig.add_subplot(g1[0, 0])
a_post = fig.add_subplot(g1[0, 1])
a_drft = fig.add_subplot(g1[0, 2])
a_spec = fig.add_subplot(g2[0, 0])
a_auc  = fig.add_subplot(g2[0, 1])
for a, L in zip([a_t, a_env, a_wm, a_risk, a_post, a_drft, a_spec, a_auc],
                'ABCDEFGH'):
    a.text(-0.17, 1.08, L, transform=a.transAxes, fontsize=13,
           va='bottom', ha='left')


def missing(a, msg):
    msg = str(msg).replace('\n', ' ')
    if len(msg) > 90:
        msg = msg[:90] + '...'
    a.axis('off')
    a.text(.5, .5, '\n'.join(msg[i:i+30] for i in range(0, len(msg), 30)),
           ha='center', va='center', fontsize=7, color='#b00')

# --------------------------------------------------------------- A  t-map
try:
    o = pd.read_csv(os.path.join(K, 'tfr_lmer_high_spinner_low_spinner.csv')) \
          .pivot_table(index='time', columns='freq', values='tstat')
    times = np.asarray(o.index, float); freqs = np.asarray(o.columns, float)
    V = o.values.T
    v = np.nanpercentile(np.abs(V), 99)
    im = a_t.imshow(V, aspect='auto', origin='lower', cmap='RdBu_r', interpolation='bilinear',
                    vmin=-v, vmax=v,
                    extent=[times.min(), times.max(),
                            freqs.min(), freqs.max()])
    _lab, _n = nd_label(np.abs(V) >= 2.0)
    if _n:
        _sz = [int((_lab == k).sum()) for k in range(1, _n + 1)]
        _b = int(np.argmax(_sz)) + 1
        a_t.contour(times, freqs, (_lab == _b).astype(float), levels=[0.5],
                    colors='k', linewidths=1.0, linestyles='dashed')
        _ix = np.argwhere(_lab == _b)
        print('panel A outlined region: %d cells, %.0f to %.0f Hz, '
              '%+.3f to %+.3f s  (%d suprathreshold regions)'
              % (_sz[_b - 1], freqs[_ix[:, 0].min()], freqs[_ix[:, 0].max()],
                 times[_ix[:, 1].min()], times[_ix[:, 1].max()], _n))
    a_t.axvline(0, color='k', lw=0.8, ls='--')
    a_t.set(xlabel='Time from selection (s)', ylabel='Frequency (Hz)',
            xlim=(-0.5, 1.0))
    cb = fig.colorbar(im, ax=a_t, fraction=0.046, pad=0.03)
    cb.set_label('t, low-risk minus high-risk', fontsize=7)
    a_t.set_title('Low-risk minus high-risk selections', fontsize=9, loc='left')
except Exception as e:
    missing(a_t, 't-map unavailable\n%s' % e)

# ------------------------------------------------ B  envelope by choice
try:
    panel_b(a_env, a_wm)
except Exception as e:
    missing(a_env, 'panel B failed\n%s' % e)
    missing(a_wm, 'panel C failed\n%s' % e)

# ------------------------------------------------------ C  risk scaling
try:
    c = pd.read_csv(os.path.join(B, 'fig_risk_scaling_linear', 'cells.csv'))
    a_risk.axhline(0, color='0.85', lw=0.8)
    for steep, col in [(0, MILD), (1, STEEP)]:
        s = c[c.steep == steep].sort_values('risk_numeric')
        a_risk.plot(s.risk_numeric, s['mean'], '-o', color=col, lw=2.0, ms=6)
        a_risk.errorbar(s.risk_numeric, s['mean'],
                        yerr=[s['mean'] - s.lo, s.hi - s['mean']],
                        fmt='none', ecolor=col, lw=1.6, capsize=3)
    a_risk.set_xticks(sorted(c.risk_numeric))
    a_risk.set(xlabel='Risk taken: chosen minus unchosen (points)',
               ylabel='Pre-selection beta (z)')
    a_risk.legend(handles=[Line2D([], [], color=MILD, lw=2,
                                  label='67/33 wheel'),
                           Line2D([], [], color=STEEP, lw=2,
                                  label='90/10 wheel')],
                  fontsize=7, frameon=False, loc='upper right')
except Exception as e:
    missing(a_risk, 'risk scaling unavailable\n%s' % e)

# ---------------------------------------------------- D  drift posterior
try:
    panel_d(a_post)
except Exception as e:
    missing(a_post, 'panel D failed\n%s' % e)

# ----------------------------------------- E  drift across the beta range
try:
    panel_e(a_drft)
except Exception as e:
    missing(a_drft, 'panel E unavailable\n%s' % e)

# ---------------------------------------------- F  parameter specificity
try:
    SRC = [('hssm_beta_simple_summary.csv', 'v_beta_z', 'drift rate'),
           ('hssm_beta_onbound_summary.csv', 'a_beta_z', 'boundary'),
           ('hssm_beta_onstart_summary.csv', 'z_beta_z', 'starting point')]
    ys, ms, los, his, labs = [], [], [], [], []
    for i, (f, term, lab) in enumerate(SRC):
        s = pd.read_csv(os.path.join(B, 'ddm_beta', f), index_col=0)
        r = s.loc[term]
        lo = [c for c in s.columns if 'hdi' in c and '2.5' in c or
              c.startswith('hdi_3')]
        hi = [c for c in s.columns if 'hdi' in c and '97' in c]
        ys.append(i); ms.append(r['mean'])
        los.append(r[lo[0]]); his.append(r[hi[0]]); labs.append(lab)
    a_spec.errorbar(ms, ys, xerr=[np.array(ms) - np.array(los),
                                  np.array(his) - np.array(ms)],
                    fmt='o', color=INK, ms=7, lw=1.8, capsize=3)
    a_spec.axvline(0, color='k', lw=0.8, ls='--')
    a_spec.set_yticks(ys); a_spec.set_yticklabels(labs)
    a_spec.set(xlabel='Effect of pre-selection beta', ylim=(-0.6, 2.6))
    a_spec.set_title('Beta acts mainly on the drift rate', fontsize=9,
                     loc='left')
except Exception as e:
    missing(a_spec, 'specificity panel unavailable\n%s' % e)

# ------------------------------------------------- G  AUC by quintile
try:
    r = pd.read_csv(os.path.join(B, 'auc_by_quintile', 'auc_by_quintile.csv'))
    for k, col, mk, lab in [('wheel', BLUE, 'o', 'wheel only'),
                            ('beta', RED, 's', 'beta only'),
                            ('joint', GREEN, '^', 'wheel and beta')]:
        s = r[r.predictor == k].sort_values('quintile')
        a_auc.plot(s.quintile, s.auc, '-' + mk, color=col, ms=5, lw=1.5,
                   label=lab)
        a_auc.fill_between(s.quintile, s.lo, s.hi, color=col, alpha=0.15,
                           lw=0)
    a_auc.axhline(0.5, color='0.5', lw=0.8, ls='--')
    a_auc.set_xticks([1, 2, 3, 4, 5])
    a_auc.set(xlabel='Session quintile', ylabel='AUC for the high-risk selection')
    a_auc.legend(fontsize=7, frameon=False, loc='lower left')
    a_auc.set_title('Only beta loses predictive power', fontsize=9,
                    loc='left')
except Exception as e:
    missing(a_auc, 'AUC panel unavailable\n%s' % e)

for e in ('pdf', 'png'):
    fig.savefig(os.path.join(OUT, 'fig3_assembled_v2.' + e),
                dpi=300 if e == 'png' else None)
print('\nwrote fig3_assembled_v2.{pdf,png} in', OUT)
