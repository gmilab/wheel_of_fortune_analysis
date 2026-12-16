"""Recompute TFR cluster p-values on 19 participants, correctly.

Two things went wrong in the published version:
  1. the null pooled every cluster from each permutation instead of its largest
  2. the observed map was cropped to -0.5 to 1 s while the null used the full epoch
Here the null takes the max per permutation and the window is identical on both sides.
"""
import os, glob
import numpy as np, pandas as pd
from scipy.ndimage import label
from scipy.stats import percentileofscore

D = '${WOF_SOURCE}/wof/analysis/striatum_only_revisedSept2026'
OUT = '${WOF_WORK}/wof_revision/derivatives/fig3a'
THRESH = 2.0
WINDOWS = {'full epoch': None, '-0.5 to 1 s': (-0.5, 1.0)}
CONTRASTS = {
    'low_lose vs low_win':        ('tfr_lmer_low_lose_low_win.csv',        'low_lose_vs_low_win'),
    'low_lose vs high_lose':      ('tfr_lmer_low_lose_high_lose.csv',      'low_lose_vs_high_lose'),
    'low_win vs high_win':        ('tfr_lmer_low_win_high_win.csv',        'low_win_vs_high_win'),
    'high_spinner vs low_spinner':('tfr_lmer_high_spinner_low_spinner.csv','high_spinner_vs_low_spinner'),
}
os.makedirs(OUT, exist_ok=True)


def tmap(df, win):
    d = df if win is None else df[(df.time >= win[0]) & (df.time <= win[1])]
    return d.pivot_table(index='time', columns='freq', values='tstat')


def clusters(p):
    m = np.where(np.abs(p.values) >= THRESH, p.values, 0)
    lab, n = label(m != 0)
    out = []
    for k in range(1, n + 1):
        idx = np.argwhere(lab == k)
        out.append({
            'size': int((lab == k).sum()),
            't0': p.index[idx[:, 0].min()], 't1': p.index[idx[:, 0].max()],
            'f0': p.columns[idx[:, 1].min()], 'f1': p.columns[idx[:, 1].max()],
            'peak_t': p.values[lab == k][np.argmax(np.abs(p.values[lab == k]))],
        })
    return sorted(out, key=lambda c: -c['size'])


rows = []
for name, (obs_f, perm_dir) in CONTRASTS.items():
    obs = pd.read_csv(os.path.join(D, obs_f))
    if 'tstat' not in obs.columns:
        print(f'{name}: columns are {list(obs.columns)}, skipping'); continue
    files = sorted(glob.glob(os.path.join(D, 'permutations', perm_dir, '*.csv')))
    print(f'\n{"="*74}\n{name}   ({len(files)} permutations)')
    perms = [pd.read_csv(f) for f in files]

    for wname, win in WINDOWS.items():
        null = []
        for pf in perms:
            cs = clusters(tmap(pf, win))
            null.append(cs[0]['size'] if cs else 0)
        null = np.array(null)
        obs_cs = clusters(tmap(obs, win))
        print(f'\n  window: {wname}   null max-cluster: '
              f'median {np.median(null):.0f}, 95th pct {np.percentile(null,95):.0f}, '
              f'max {null.max():.0f}')
        if not obs_cs:
            print('    no suprathreshold cluster'); continue
        for c in obs_cs[:4]:
            p = 1 - percentileofscore(null, c['size']) / 100.0
            beta = 'BETA' if (c['f0'] <= 30 and c['f1'] >= 13) else '    '
            print(f"    {beta} size {c['size']:5d}  "
                  f"{c['t0']:+.2f} to {c['t1']:+.2f} s, "
                  f"{c['f0']:.0f} to {c['f1']:.0f} Hz, "
                  f"peak t {c['peak_t']:+.2f},  p = {p:.3f}")
            rows.append(dict(contrast=name, window=wname, **c, p=p))

pd.DataFrame(rows).to_csv(os.path.join(OUT, 'cluster_results.csv'), index=False)
print(f'\nWritten: {os.path.join(OUT, "cluster_results.csv")}')
