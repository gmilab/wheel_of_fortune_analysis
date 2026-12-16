# Per-condition TFR clusters against a pre-outcome baseline (-1.0 to -0.5 s),
# the same baseline used for the evoked-response analysis. Clusters on |t| with
# the threshold and 4-connectivity of fig2_assemble_v3.py; null by sign-flipping
# participant maps, max cluster mass.
import os, re, glob
import numpy as np
import pandas as pd
import mne
from scipy import ndimage, stats
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

SRC = '${WOF_SOURCE}/wof/analysis/striatum_only_revisedSept2026/subject_specific_epochs'
OUT = '${WOF_WORK}/wof_revision/derivatives/tfr_cluster_by_outcome_base'
NORM = (-1.5, 1.5)
BASE = (-1.0, -0.5)
TEST = (-0.5, 1.0)
THRESH = 2.0
N_PERM = 1000
SEED = 20261130

assert OUT.startswith('${WOF_WORK}/'), 'refusing to write outside own tree'
os.makedirs(OUT, exist_ok=True)

files = sorted(glob.glob(os.path.join(SRC, '*_striatum_tfr.h5')))
best = {}
for f in files:
    b = os.path.basename(f)
    sub = b.split('_')[0]
    m = re.search(r'day(\d+)', b)
    day = int(m.group(1)) if m else 0
    if sub not in best or day < best[sub][0]:
        best[sub] = (day, f)
sel_files = [best[s][1] for s in sorted(best)]
print('%d subjects after first-session filter' % len(sel_files))

store = {'lose': [], 'win': []}
freqs = times = nm = bm = tm = None
for f in sel_files:
    sub = os.path.basename(f).split('_')[0]
    t = mne.time_frequency.read_tfrs(f)
    if isinstance(t, list):
        t = t[0]
    if freqs is None:
        freqs = t.freqs.copy()
        times = t.times.copy()
        nm = (times >= NORM[0]) & (times <= NORM[1])
        bm = (times >= BASE[0]) & (times < BASE[1])
        tm = (times >= TEST[0]) & (times <= TEST[1])
    names = t.metadata['event_name'].astype(str).values
    d = t.data[:, 0, :, :]
    mu = d[:, :, nm].mean(axis=2, keepdims=True)
    sd = d[:, :, nm].std(axis=2, ddof=1, keepdims=True)
    z = (d - mu) / sd
    nlo = nwi = 0
    for side in ('lose', 'win'):
        k = np.array([side in n for n in names])
        cond = z[k].mean(axis=0)
        base = cond[:, bm].mean(axis=1, keepdims=True)
        store[side].append(cond[:, tm] - base)
        if side == 'lose':
            nlo = int(k.sum())
        else:
            nwi = int(k.sum())
    print('  %s: %d loss, %d win' % (sub, nlo, nwi))
    del t, d, z

A = {k: np.stack(v, axis=0) for k, v in store.items()}
tt = times[tm]
np.savez(os.path.join(OUT, 'subject_maps.npz'), loss=A['lose'], win=A['win'], freqs=freqs, times=tt)

def label_clusters(tmap):
    tmap = np.nan_to_num(tmap, nan=0.0)
    lab, n = ndimage.label(np.abs(tmap) >= THRESH)
    out = []
    for k in range(1, n + 1):
        m = lab == k
        out.append({'mask': m, 'size': int(m.sum()), 'mass': float(np.abs(tmap[m]).sum()),
                    'sign': float(np.sign(tmap[m].sum()))})
    return out

rng = np.random.default_rng(SEED)
rows = []
masks = {}
for side, key in (('lose', 'loss'), ('win', 'win')):
    X = A[side]
    nsub = X.shape[0]
    obs = label_clusters(stats.ttest_1samp(X, 0.0, axis=0).statistic)
    null = np.zeros(N_PERM)
    for p in range(N_PERM):
        s = rng.choice([-1.0, 1.0], size=(nsub, 1, 1))
        cl = label_clusters(stats.ttest_1samp(X * s, 0.0, axis=0).statistic)
        null[p] = max([c['mass'] for c in cl]) if cl else 0.0
    keep = []
    for c in sorted(obs, key=lambda c: -c['mass']):
        pv = (1.0 + float((null >= c['mass']).sum())) / (1.0 + N_PERM)
        fi, ti = np.where(c['mask'])
        rows.append({'condition': key, 'size_cells': c['size'], 'mass': c['mass'],
                     'sign': 'positive' if c['sign'] > 0 else 'negative',
                     'f_lo': float(freqs[fi.min()]), 'f_hi': float(freqs[fi.max()]),
                     't_lo': float(tt[ti.min()]), 't_hi': float(tt[ti.max()]),
                     'p_max': pv, 'n_clusters_total': len(obs), 'n_subjects': nsub})
        if pv < 0.05:
            keep.append(c['mask'])
    masks[side] = keep
    print('%s: %d clusters, %d significant' % (key, len(obs), len(keep)))

res = pd.DataFrame(rows)
res.to_csv(os.path.join(OUT, 'cluster_results.csv'), index=False)

M = {'lose': A['lose'].mean(axis=0), 'win': A['win'].mean(axis=0)}
lim = max(np.nanpercentile(np.abs(M[k]), 99) for k in M)
print('colour limit +/- %.2f' % lim)

fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.6), sharey=True)
titles = {'lose': 'Losses', 'win': 'Wins'}
for ax, side, letter in zip(axes, ('lose', 'win'), ('A', 'B')):
    im = ax.pcolormesh(tt, freqs, M[side], cmap='RdBu_r', vmin=-lim, vmax=lim, shading='auto')
    for m in masks[side]:
        ax.contour(tt, freqs, m.astype(float), levels=[0.5], colors='k', linewidths=1.0)
    ax.axvline(0.0, color='k', ls='--', lw=0.8)
    ax.axhline(4.0, color='k', ls=':', lw=0.8)
    ax.set_xlabel('Time from outcome (s)')
    ax.set_title(titles[side])
    ax.text(-0.14, 1.06, letter, transform=ax.transAxes, fontsize=13, fontweight='bold', va='top')
axes[0].set_ylabel('Frequency (Hz)')
cb = fig.colorbar(im, ax=axes, fraction=0.035, pad=0.02)
cb.set_label('Power change from baseline (z)')
fig.savefig(os.path.join(OUT, 'tfr_cluster_by_outcome_base.pdf'))
fig.savefig(os.path.join(OUT, 'tfr_cluster_by_outcome_base.png'), dpi=200)

with open(os.path.join(OUT, 'summary.txt'), 'w') as fh:
    fh.write('Per-condition TFR clusters, baseline-corrected, losses and wins pooled\n')
    fh.write('subjects %d | baseline %s s | test window %s s | threshold |t| >= %.1f | n_perm %d\n'
             % (A['lose'].shape[0], str(BASE), str(TEST), THRESH, N_PERM))
    fh.write('clusters on |t|, 4-connectivity, null = max cluster mass over sign-flips\n\n')
    fh.write(res[res.p_max < 0.2].to_string(index=False))
    fh.write('\n')
print('wrote cluster_results.csv, summary.txt and the figure in %s' % OUT)
