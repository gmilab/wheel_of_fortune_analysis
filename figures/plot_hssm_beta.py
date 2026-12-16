#!/usr/bin/env python
"""
Figure: VS beta on drift, with beta entered continuously
=========================================================
The other beta figure splits trials at each participant's median, which is
coarser than the data allow. This one uses the hierarchical fit in which beta
enters as a real-valued regressor on every trial, with no binning:

    v ~ 1 + beta_z + highly_imbalanced + (1 | participant)

fitted in HSSM across all 19 participants and 1069 trials at once. The
likelihood is evaluated per trial, so nothing has to be grouped into levels.

  A  posterior for the beta coefficient on drift, with the 95% credible
     interval and the proportion of the posterior below zero
  B  what that implies: drift across the observed range of beta, on each
     wheel type, with the uncertainty band from the posterior
  C  the same coefficient from every method tried, so the binning question
     can be judged at a glance

Reads the saved posterior; runs no new model.

  ${WOF_WORK}/software/envs/ddmgpu/bin/python plot_hssm_beta.py
"""

import glob
import os
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

IDATA = ('${WOF_WORK}/wof_revision/derivatives/ddm_beta/'
         'hssm_beta_simple_idata.nc')
BETA_DIR = ('${WOF_SOURCE}/wof/analysis/striatum_only_revisedSept2026/'
            'beta_band/subject_specific_epochs')
OUTDIR = '${WOF_WORK}/wof_revision/derivatives/ddm_beta'
WINDOW = (-0.12, 0.0)

# every estimate of the same effect, for panel C
METHODS = [
    ('continuous\n(HSSM)', None, None, 'hssm'),
    ('median split\n(LMER)', -0.357, (-0.540, -0.174), 'other'),
    ('3 levels\n(trend)', -0.193, (-0.328, -0.057), 'other'),
    ('PyDDM\n3 bins', -0.095, None, 'other'),
    ('PyDDM\n5 bins', -0.103, None, 'other'),
]


def _out(name):
    real = os.path.realpath(OUTDIR)
    if not real.startswith('${WOF_WORK}/'):
        sys.exit('refusing to write outside Adrian\'s tree')
    return os.path.join(real, name)


def observed_beta_range():
    """The z-scored beta actually observed, for the x-axis of panel B."""
    vals = []
    for f in sorted(glob.glob(os.path.join(
            BETA_DIR, '*_striatum_betaband_epochs.csv'))):
        d = pd.read_csv(f)
        d = d[d.condition.astype(str).str.contains('spinner')]
        if d.empty:
            continue
        d = d[(d.time >= WINDOW[0]) & (d.time <= WINDOW[1])]
        d['trial'] = d.epoch // 3 + 1
        g = (d.groupby(['subject', 'session', 'trial'])
             .amplitude_envelope_normalized.mean())
        vals.append((g - g.mean()) / (g.std() if g.std() else 1))
    v = pd.concat(vals)
    return v


def main():
    import arviz as az
    if not os.path.exists(IDATA):
        sys.exit(f'not found: {IDATA}')
    idata = az.from_netcdf(IDATA)
    post = idata.posterior
    b = post['v_beta_z'].values.ravel()
    v0 = post['v_Intercept'].values.ravel()
    vodds = post['v_highly_imbalanced'].values.ravel()
    lo, hi = np.percentile(b, [2.5, 97.5])
    p_neg = float((b < 0).mean())

    beta_obs = observed_beta_range()
    grid = np.linspace(np.percentile(beta_obs, 1),
                       np.percentile(beta_obs, 99), 80)

    fig = plt.figure(figsize=(16, 5.0))
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1.15, 1.0], wspace=0.55)

    # ---- A: the posterior -------------------------------------------
    ax = fig.add_subplot(gs[0, 0])
    ax.hist(b, bins=60, color='#7b4f9d', alpha=.55, edgecolor='none')
    ax.axvline(0, c='0.3', lw=1.2)
    ax.axvline(b.mean(), c='#4a2d66', lw=2)
    ax.plot([lo, hi], [0, 0], c='#4a2d66', lw=4, solid_capstyle='butt')
    ax.set_xlabel('effect of beta on drift (per SD)')
    ax.set_ylabel('posterior samples')
    ax.set_yticks([])
    ax.set_title('A   Posterior for the beta coefficient', loc='left',
                 fontsize=11)
    ax.spines[['top', 'right', 'left']].set_visible(False)
    ax.text(0.0, -0.24,
            f'mean {b.mean():+.3f}, 95% CrI [{lo:+.3f}, {hi:+.3f}]\n'
            f'{p_neg:.1%} of the posterior is below zero',
            transform=ax.transAxes, fontsize=8.5, va='top', color='0.3',
            linespacing=1.6)

    # ---- B: implied drift across the observed beta range --------------
    ax = fig.add_subplot(gs[0, 1])
    for odds, lab, colour in [(0, 'mild wheels', '#2e8b74'),
                              (1, 'steep wheels', '#7b4f9d')]:
        draws = (v0[None, :] + b[None, :] * grid[:, None]
                 + vodds[None, :] * odds)
        m = draws.mean(axis=1)
        q = np.percentile(draws, [2.5, 97.5], axis=1)
        ax.fill_between(grid, q[0], q[1], color=colour, alpha=.18, lw=0)
        ax.plot(grid, m, c=colour, lw=2.2, label=lab)
    ax.axhline(0, c='0.5', lw=1, ls=':')
    ax.set_xlabel('pre-choice VS beta (SD within participant)')
    ax.set_ylabel('drift rate')
    ax.set_title('B   Drift across the observed range of beta', loc='left',
                 fontsize=11)
    ax.legend(frameon=False, fontsize=9, loc='lower left')
    ax.spines[['top', 'right']].set_visible(False)
    ax.text(0.0, -0.24,
            'Negative drift means evidence flowing towards the safe option, '
            'so both lines\nfall as beta rises. Bands are 95% credible '
            'intervals.',
            transform=ax.transAxes, fontsize=8.5, va='top', color='0.3',
            linespacing=1.6)

    # ---- C: every method, side by side --------------------------------
    ax = fig.add_subplot(gs[0, 2])
    ys = np.arange(len(METHODS))[::-1]
    for y, (lab, est, ci, kind) in zip(ys, METHODS):
        if kind == 'hssm':
            est, ci = b.mean(), (lo, hi)
        colour = '#7b4f9d' if kind == 'hssm' else '0.45'
        size = 90 if kind == 'hssm' else 55
        if ci is not None:
            ax.plot(ci, [y, y], c=colour, lw=2.2, solid_capstyle='round')
        ax.scatter([est], [y], s=size, c=colour, zorder=3)
    ax.axvline(0, c='0.3', lw=1.2)
    ax.set_yticks(ys)
    ax.set_yticklabels([m[0] for m in METHODS], fontsize=8.5,
                       linespacing=1.3)
    ax.set_xlabel('effect of beta on drift')
    ax.set_title('C   Every method tried', loc='left', fontsize=11)
    ax.spines[['top', 'right', 'left']].set_visible(False)
    ax.text(0.0, -0.24,
            'Purple, the continuous fit. The estimates are on different '
            'scales: a contrast between\nhalves, a trend across levels, '
            'and per-SD slopes. Compare direction, not magnitude.\n'
            'PyDDM points are group means of per-participant fits and have '
            'no interval on this scale.',
            transform=ax.transAxes, fontsize=8.5, va='top', color='0.3',
            linespacing=1.6)

    fig.suptitle('VS beta on the drift rate, with beta entered continuously '
                 'on every trial (no binning)', fontsize=12.5)
    fig.tight_layout(rect=(0, 0.06, 1, 0.93))
    png = _out('hssm_beta_figure.png')
    fig.savefig(png, dpi=300)
    fig.savefig(png.replace('.png', '.pdf'))
    print('Written:', png)
    print('Written:', png.replace('.png', '.pdf'))
    print(f'\nv_beta_z mean {b.mean():+.4f}, 95% CrI [{lo:+.4f}, {hi:+.4f}], '
          f'P(<0) = {p_neg:.4f}')
    print(f'beta_z observed range {beta_obs.min():+.2f} to '
          f'{beta_obs.max():+.2f}, plotted 1st-99th percentile')


if __name__ == '__main__':
    main()
