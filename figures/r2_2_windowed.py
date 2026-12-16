#!/usr/bin/env python
"""
R2.2 — windowed test over the manuscript's pre-specified window
===============================================================
With ~30 high-risk-win trials, a time-resolved test is
underpowered, so test the MEAN response over a fixed window instead.

WHY THE WINDOW IS NOT CHOSEN FROM THESE DATA
--------------------------------------------
Picking the window where the effect looks largest would be circular. It is not
picked here: the manuscript already specifies -200 to +200 ms from feedback
onset ("This divergence in low-frequency activity peaked around the time of
outcome presentation (-200 to +200 ms from feedback onset)"). That window was
published before this contrast was run, so using it is pre-specified with
respect to the present test.

For transparency the script also reports two sensitivity windows. These are
NOT the primary result and should not be cherry-picked - they are there so a
reviewer can see the answer does not hinge on the exact bounds.

MODEL
-----
The envelope is averaged over the window WITHIN EACH TRIAL, then

    mean_envelope ~ condition + (1|subject)

is fitted once. One test per contrast, so no multiple-comparison correction is
required. Trial-level rather than participant-mean, which matters here: the
per-participant spread for high-risk wins is very wide, so a paired test on
subject means has almost no power.

Condition labels come from the behavioural record (it is authoritative
over the trigger codes).

READ/WRITE POLICY
-----------------
Reads the source data tree; writes ONLY under ${WOF_WORK}/.

Run on gmi-c02:
  ${WOF_PYTHON}/miniconda3/envs/seeg_analysis/bin/python r2_2_windowed.py

Adrian Aleman, September 2026
"""

import os
import sys
import contextlib
import io
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from pymer4.models import Lmer

# ---------------------------------------------------------------------------

ENVELOPES = ('${WOF_WORK}/wof_revision/derivatives/r2_2_lmer_v2/'
             'envelopes.csv')
TRIAL_TABLE = ('${WOF_WORK}/wof_revision/derivatives/trial_table/'
               'trial_table.csv')
OUTDIR = '${WOF_WORK}/wof_revision/derivatives/r2_2_windowed'

# The manuscript's own window - the primary, pre-specified analysis
PRIMARY_WINDOW = (-0.200, 0.200)
# Reported only as sensitivity checks
SENSITIVITY_WINDOWS = [(0.0, 0.400), (-0.100, 0.300)]

CONTRASTS = [
    ('low_lose_vs_high_lose', 'low_lose', 'high_lose'),
    ('low_lose_vs_high_win',  'low_lose', 'high_win'),
    ('low_lose_vs_low_win',   'low_lose', 'low_win'),
]

COLORS = {'low_lose': '#c1272d', 'low_win': '#0b7fab',
          'high_lose': '#7b4ea3', 'high_win': '#5aa9d6'}


def _assert_safe_outdir():
    real = os.path.realpath(OUTDIR)
    if not real.startswith('${WOF_WORK}/'):
        sys.exit(f'REFUSING TO RUN: {real} is outside ${WOF_WORK}/')
    os.makedirs(real, exist_ok=True)
    return real


def _out(name):
    path = os.path.realpath(os.path.join(OUTDIR, name))
    if not path.startswith(os.path.realpath(OUTDIR)):
        raise RuntimeError(f'Refusing to write outside OUTDIR: {path}')
    return path


def fit(df, ref_level):
    """One LMER on trial-mean envelope. Returns the full coefficient row."""
    with contextlib.redirect_stdout(io.StringIO()), \
         contextlib.redirect_stderr(io.StringIO()):
        m = Lmer('mean_envelope ~ condition + (1|subject)', data=df)
        m.fit(summarize=False)
        s = m.summary()
    key = f'condition{ref_level}'
    if key not in s.index:
        return None
    r = s.loc[key]
    return {'estimate': float(r['Estimate']),
            'ci_lo': float(r['2.5_ci']), 'ci_hi': float(r['97.5_ci']),
            'se': float(r['SE']), 'df': float(r['DF']),
            't': float(r['T-stat']), 'p': float(r['P-val'])}


def main():
    outdir = _assert_safe_outdir()
    print(f'Writing : {outdir}')
    print(f'Primary window (from the manuscript): '
          f'{PRIMARY_WINDOW[0]} to {PRIMARY_WINDOW[1]} s\n')

    if not os.path.exists(ENVELOPES):
        sys.exit(f'Envelope cache not found: {ENVELOPES}\n'
                 'Run r2_2_lmer_contrasts_v2.py first.')
    env = pd.read_csv(ENVELOPES)
    tt = pd.read_csv(TRIAL_TABLE)[['subject', 'session', 'trial',
                                   'risk', 'win_lose']]

    env['time'] = env['time'].round(6)
    env = env[env['family'] == 'outcome'].merge(
        tt, on=['subject', 'session', 'trial'], how='inner')
    env['condition'] = (env['risk'] + '_' +
                        env['win_lose'].replace({'loss': 'lose'}))
    print(f'{env["subject"].nunique()} participants, '
          f'{env.drop_duplicates(["subject","session","trial"]).shape[0]} '
          f'trials\n')

    lines = ['R2.2 - windowed test over the pre-specified window', '=' * 62,
             '',
             'Model: mean_envelope ~ condition + (1|subject), one fit per',
             'contrast on the trial-mean envelope. No correction needed.',
             f'Primary window {PRIMARY_WINDOW[0]} to {PRIMARY_WINDOW[1]} s, '
             'taken from the manuscript Results, so it is not selected from',
             'these data.',
             'Condition labels from the behavioural record.', '']
    rows = []

    for wname, win in ([('primary', PRIMARY_WINDOW)] +
                       [(f'sensitivity_{w[0]}_{w[1]}', w)
                        for w in SENSITIVITY_WINDOWS]):
        sub = env[(env['time'] >= win[0]) & (env['time'] < win[1])]
        trial_mean = (sub.groupby(['subject', 'session', 'trial',
                                   'condition'])['envelope']
                      .mean().reset_index(name='mean_envelope'))

        header = (f'--- {wname}: {win[0]} to {win[1]} s ---'
                  if wname != 'primary'
                  else f'=== PRIMARY: {win[0]} to {win[1]} s '
                       f'(manuscript window) ===')
        print(header)
        lines.append(header)

        for name, ca, cb in CONTRASTS:
            d = trial_mean[trial_mean['condition'].isin([ca, cb])].copy()
            counts = (d.groupby(['subject', 'condition']).size()
                      .unstack(fill_value=0))
            both = counts[(counts.get(ca, 0) > 0) &
                          (counts.get(cb, 0) > 0)].index
            d = d[d['subject'].isin(both)]
            if len(both) < 5:
                print(f'  {name}: only {len(both)} participants, skipped')
                continue

            ref = max(ca, cb)
            r = fit(d, ref)
            if r is None:
                print(f'  {name}: model failed')
                continue

            n_a = int(counts.loc[both, ca].sum())
            n_b = int(counts.loc[both, cb].sum())
            # sign: report as ca minus cb regardless of pymer4's reference
            est = -r['estimate'] if ref == cb else r['estimate']
            tval = -r['t'] if ref == cb else r['t']
            lo, hi = ((-r['ci_hi'], -r['ci_lo']) if ref == cb
                      else (r['ci_lo'], r['ci_hi']))

            msg = (f'  {name}: {ca} - {cb} = {est:+.4f} '
                   f'[{lo:+.4f}, {hi:+.4f}], t({r["df"]:.0f}) = {tval:+.2f}, '
                   f'p = {r["p"]:.4f}  (n = {len(both)} participants, '
                   f'{n_a}/{n_b} trials)')
            print(msg)
            lines.append(msg)
            rows.append({'window': wname, 'tmin': win[0], 'tmax': win[1],
                         'contrast': name, 'estimate': est, 'ci_lo': lo,
                         'ci_hi': hi, 'se': r['se'], 'df': r['df'],
                         't': tval, 'p': r['p'], 'n_subjects': len(both),
                         f'n_{ca}': n_a, f'n_{cb}': n_b})
        print()
        lines.append('')

    pd.DataFrame(rows).to_csv(_out('windowed_results.csv'), index=False)

    # ---- figure: per-participant means in the primary window ----
    sub = env[(env['time'] >= PRIMARY_WINDOW[0]) &
              (env['time'] < PRIMARY_WINDOW[1])]
    tm = (sub.groupby(['subject', 'session', 'trial', 'condition'])['envelope']
          .mean().reset_index(name='mean_envelope'))
    fig, axes = plt.subplots(1, len(CONTRASTS),
                             figsize=(4.2 * len(CONTRASTS), 3.6),
                             squeeze=False)
    for ax, (name, ca, cb) in zip(axes[0], CONTRASTS):
        sm = (tm[tm['condition'].isin([ca, cb])]
              .groupby(['subject', 'condition'])['mean_envelope']
              .mean().unstack())
        sm = sm.dropna()
        for i, cond in enumerate((ca, cb)):
            ax.scatter(np.full(len(sm), i) + np.random.uniform(-.06, .06,
                                                               len(sm)),
                       sm[cond], color=COLORS.get(cond, 'k'), s=34, zorder=3)
        for _, row in sm.iterrows():
            ax.plot([0, 1], [row[ca], row[cb]], color='0.7', lw=0.8, zorder=1)
        ax.set_xticks([0, 1])
        # Same colour for the same condition in every panel, matching the
        # time-course figures.
        ax.set_xticklabels([ca, cb], fontsize=8)
        ax.axhline(0, color='0.6', lw=0.6)
        ax.set_ylabel('Mean envelope (z)')
        n_tr = (tm[tm['condition'].isin([ca, cb]) &
                   tm['subject'].isin(sm.index)]
                .groupby('condition').size())
        ax.set_title(f'{name}\nn = {len(sm)} participants; '
                     f'{n_tr.get(ca, 0)}/{n_tr.get(cb, 0)} trials',
                     fontsize=8.5)
        for s_ in ('top', 'right'):
            ax.spines[s_].set_visible(False)
    fig.suptitle(f'Mean 1-4 Hz envelope, {PRIMARY_WINDOW[0]} to '
                 f'{PRIMARY_WINDOW[1]} s', fontsize=10)
    fig.tight_layout()
    fig.savefig(_out('windowed_subject_means.png'), dpi=300)
    fig.savefig(_out('windowed_subject_means.pdf'))

    lines += ['NOTE', '-' * 62,
              'The primary window is the one already reported in the',
              'manuscript, so it is not selected from these data. The',
              'sensitivity windows are reported for transparency only and',
              'should not be substituted for the primary result if they',
              'happen to be more favourable.',
              '',
              'Trial counts are printed with every contrast because they are',
              'the explanation for any null: high-risk wins are the rarest',
              'outcome in the design.']

    with open(_out('summary.txt'), 'w') as f:
        f.write('\n'.join(lines))
    print('\n'.join(lines[-12:]))
    print(f'\nWritten to {outdir}')


if __name__ == '__main__':
    main()
