"""Supplementary figure for the R3.3 joint behavioural model.

A  fitted utility exponent per participant
B  variance of the linear predictor attributable to each term
C  joint model coefficients with confidence intervals

Writes only under ${WOF_WORK}/.
"""
import os, sys
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = '${WOF_WORK}'
B    = os.path.join(ROOT, 'wof_revision', 'derivatives', 'r3_3_joint')
OUT  = os.path.join(ROOT, 'wof_revision', 'derivatives', 'figS9_eu_model')
if not os.path.realpath(OUT).startswith(ROOT + os.sep):
    sys.exit('refusing to write outside ' + ROOT)
os.makedirs(OUT, exist_ok=True)

INK, RED, BLUE = '#222', '#d7301f', '#2c7fb8'
fig, ax = plt.subplots(1, 3, figsize=(13.6, 4.2))

# ------------------------------------------------------------------ A
try:
    F = pd.read_csv(os.path.join(B, 'eu_fits.csv'))
    v = F.alpha.values
    rng = np.random.default_rng(0)
    ax[0].scatter(v, rng.uniform(-.25, .25, len(v)), s=34, color=INK,
                  alpha=.7, edgecolors='none')
    ax[0].axvline(1.0, color=RED, ls='--', lw=1.3)
    ax[0].axvline(np.median(v), color=BLUE, lw=1.8)
    ax[0].text(1.0, .46, ' risk neutral', color=RED, fontsize=8, va='top')
    ax[0].text(np.median(v), -.46, 'median %.2f ' % np.median(v),
               color=BLUE, fontsize=8, ha='right', va='bottom')
    ax[0].set_yticks([]); ax[0].set_ylim(-.6, .6)
    ax[0].set(xlabel='Fitted utility exponent (alpha)')
    ax[0].set_title('Utility curvature, %d participants' % len(v),
                    fontsize=9.5, loc='left')
    print('alpha: median %.3f, range %.3f to %.3f, %d of %d below 1'
          % (np.median(v), v.min(), v.max(), int((v < 1).sum()), len(v)))
except Exception as e:
    ax[0].axis('off'); ax[0].text(.5, .5, 'A: %s' % e, ha='center',
                                  fontsize=8, color='#b00')

# ------------------------------------------------------------------ B
try:
    D = pd.read_csv(os.path.join(B, 'variance_decomposition.csv'))
    D = D.sort_values('share')
    ys = np.arange(len(D))
    ax[1].barh(ys, D['share'].values * 100, color=BLUE, height=.6,
               edgecolor='none')
    for y, s in zip(ys, D['share'].values * 100):
        ax[1].text(min(s + 2, 92), y, '%.2f%%' % s, va='center', fontsize=8)
    ax[1].set_yticks(ys)
    ax[1].set_yticklabels(D['label'].values, fontsize=8.5)
    ax[1].set_xlim(0, 108)
    ax[1].set(xlabel='Share of variance in the linear predictor (%)')
    ax[1].set_title('The options explain essentially all of it',
                    fontsize=9.5, loc='left')
    print('\n%s' % D[['label', 'share']].to_string(index=False))
except Exception as e:
    ax[1].axis('off'); ax[1].text(.5, .5, 'B: %s' % e, ha='center',
                                  fontsize=8, color='#b00')

# ------------------------------------------------------------------ C
try:
    C = pd.read_csv(os.path.join(B, 'joint_model_coefs.csv'), index_col=0)
    nice = {'eu_pred_z': 'EU model prediction',
            'risky_is_colour1': 'colour / side bias',
            'win_stay': 'win-stay (previous win)',
            'prev_lowrisk_loss': 'after a low-risk loss'}
    terms = [t for t in C.index if t in nice]
    ys = np.arange(len(terms))[::-1]
    for y, t in zip(ys, terms):
        e = float(C.loc[t, 'Estimate'])
        lo, hi = float(C.loc[t, '2.5_ci']), float(C.loc[t, '97.5_ci'])
        sig = lo > 0 or hi < 0
        ax[2].errorbar([e], [y], xerr=[[e - lo], [hi - e]], fmt='o',
                       color=INK if sig else '0.6', ms=7, lw=1.8, capsize=3)
    ax[2].axvline(0, color='k', lw=.8, ls='--')
    ax[2].set_yticks(ys)
    ax[2].set_yticklabels([nice[t] for t in terms], fontsize=8.5)
    ax[2].set(xlabel='Effect on log odds of the high-risk choice')
    ax[2].set_title('Only the options predict choice', fontsize=9.5,
                    loc='left')
except Exception as e:
    ax[2].axis('off'); ax[2].text(.5, .5, 'C: %s' % e, ha='center',
                                  fontsize=8, color='#b00')

for i, a in enumerate(ax):
    a.text(-0.08, 1.08, 'ABC'[i], transform=a.transAxes, fontsize=12,
           fontweight='bold', va='top')
    for sp in ('top', 'right'):
        a.spines[sp].set_visible(False)
fig.tight_layout(w_pad=2.4)
for e in ('pdf', 'png'):
    fig.savefig(os.path.join(OUT, 'FigS9_eu_model.' + e), dpi=300)
print('\nwrote FigS9_eu_model.{pdf,png} in %s' % OUT)
