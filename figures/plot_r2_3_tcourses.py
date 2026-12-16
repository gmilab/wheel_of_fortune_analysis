#!/usr/bin/env python
"""
R2.3 — why the windowed and time-resolved tests differ
======================================================
Plots the time-resolved t-statistic for each prediction-error model (neutral
trials excluded), with the |t| = 2 cluster-forming threshold and the
-200 to +200 ms window used by the windowed test.

A windowed test averages over the shaded interval, so a modest effect that
hovers near |t| = 2 across it can reach significance. The time-resolved test
instead needs a run of adjacent timepoints above threshold that is longer than
chance produces, which a modest, spread-out effect may not achieve.

Reads only the saved time courses; writes one figure under the working tree.

  ${WOF_PYTHON}/miniconda3/envs/seeg_analysis/bin/python plot_r2_3_tcourses.py
"""

import os
import glob
import sys

import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

INDIR = ('${WOF_WORK}/wof_revision/derivatives/'
         'r2_3_parametric_v3_noneutral')
OUT = os.path.join(INDIR, 'r2_3_tcourses_windowed_vs_timeresolved.png')

PANELS = [
    ('out_rew_ev', 'Obtained reward', 'conventional'),
    ('out_rew_ev_EV', 'Expected value (at outcome)', 'conventional'),
    ('out_rpe_conv', 'Conventional RPE', 'conventional'),
    ('out_rpe_cf', 'Counterfactual RPE', 'counterfactual'),
    ('out_foregone', 'Foregone reward', 'counterfactual'),
    ('loss_foregone', 'Foregone reward, losses only', 'counterfactual'),
]
WINDOW = (-0.2, 0.2)
THRESH = 2.0


def find_tcourse(name):
    for pat in (f'tstats_{name}.csv', f'tcourse_{name}.csv'):
        hits = glob.glob(os.path.join(INDIR, pat))
        if hits:
            return hits[0]
    return None


def main():
    if not os.path.realpath(OUT).startswith('${WOF_WORK}/'):
        sys.exit('refusing to write outside Adrian\'s tree')

    clusters = None
    res = os.path.join(INDIR, 'parametric_results.csv')
    if os.path.exists(res):
        clusters = pd.read_csv(res)

    fig, axes = plt.subplots(2, 3, figsize=(15, 7.5), sharex=True, sharey=True)
    missing = []
    for ax, (name, title, kind) in zip(axes.ravel(), PANELS):
        f = find_tcourse(name)
        if f is None:
            missing.append(name)
            ax.set_title(f'{title}\n(time course not found)', fontsize=10)
            continue
        tc = pd.read_csv(f)
        colour = '#3b6ea8' if kind == 'conventional' else '#c0504d'
        ax.axvspan(*WINDOW, color='0.85', zorder=0)
        ax.axhline(THRESH, ls='--', c='0.4', lw=0.8)
        ax.axhline(-THRESH, ls='--', c='0.4', lw=0.8)
        ax.axhline(0, c='0.2', lw=0.5)
        ax.axvline(0, c='0.2', lw=0.5)
        ax.plot(tc['time'], tc['tstat'], c=colour, lw=1.6)

        # mark significant clusters, if the results table records them
        label = ''
        if clusters is not None and 'model' in clusters.columns:
            c = clusters[clusters['model'] == name]
            if {'time_lo', 'time_hi', 'p'}.issubset(c.columns):
                for _, r in c.iterrows():
                    if r['p'] < 0.05:
                        ax.axvspan(r['time_lo'], r['time_hi'], ymin=0.94, ymax=1.0,
                                   color=colour, alpha=0.8)
                if len(c):
                    best = c.loc[c['p'].idxmin()]
                    label = f'best cluster p = {best["p"]:.3f}'
        ax.set_title(f'{title}\n{label}', fontsize=10)

    for ax in axes[1]:
        ax.set_xlabel('Time from feedback (s)')
    for ax in axes[:, 0]:
        ax.set_ylabel('t statistic')
    axes[0, 0].set_xlim(-0.5, 1.0)
    fig.tight_layout()
    fig.savefig(OUT, dpi=300)
    fig.savefig(OUT.replace('.png', '.pdf'))
    print(f'Written: {OUT}')
    print(f'Written: {OUT.replace(".png", ".pdf")}')
    if missing:
        print(f'No time course found for: {missing}')
        print('Available files:')
        for p in sorted(glob.glob(os.path.join(INDIR, '*.csv'))):
            print('  ', os.path.basename(p))


if __name__ == '__main__':
    main()
