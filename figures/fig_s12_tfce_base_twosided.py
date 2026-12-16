# Two-sided counterpart of fig_s12_tfce_base.py. Identical data, parameters and
# permutation seed; TFCE is integrated over |t| instead of t, so both increases
# and decreases can contribute. Writes to its own folder: nothing from the
# increases-only run is overwritten.
import os
import numpy as np, pandas as pd
from scipy import stats
from scipy.ndimage import label
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

B = '${WOF_WORK}/wof_revision/derivatives'
NPZ = os.path.join(B, 'tfr_cluster_by_outcome_base', 'subject_maps.npz')
OUT = os.path.join(B, 'fig_s12_twosided')
DH, EE, HH = 0.1, 0.5, 2.0
N_PERM, SEED = 1000, 20261203
LOWF, ALPHA = 4.0, 0.05

assert OUT.startswith('${WOF_WORK}/'), 'refusing to write outside own tree'
os.makedirs(OUT, exist_ok=True)

D = np.load(NPZ)
freqs, times = D['freqs'], D['times']
lo = freqs <= LOWF


def tfce(t):
    out = np.zeros(t.shape, dtype=float)
    tmax = float(np.nanmax(t)) if t.size else 0.0
    if not np.isfinite(tmax) or tmax <= DH:
        return out
    for h in np.arange(DH, tmax + DH, DH):
        lab, n = label(t >= h)
        if n == 0:
            continue
        sizes = np.bincount(lab.ravel())
        m = lab > 0
        out[m] += (sizes[lab[m]] ** EE) * (h ** HH) * DH
    return out


def absmap(t):
    return np.abs(np.nan_to_num(t, nan=0.0))


def pvals(null, vals):
    ns = np.sort(null)
    return (1.0 + (len(ns) - np.searchsorted(ns, vals, side='left'))) / (1.0 + len(ns))


rng = np.random.default_rng(SEED)
store, rows = {}, []
for key, nice in (('loss', 'losses'), ('win', 'wins')):
    X = D[key]
    nsub = X.shape[0]
    tobs = np.nan_to_num(stats.ttest_1samp(X, 0.0, axis=0).statistic, nan=0.0)
    e_all = tfce(absmap(tobs))
    e_low = tfce(absmap(tobs[lo, :]))
    n_all, n_low = np.zeros(N_PERM), np.zeros(N_PERM)
    for p in range(N_PERM):
        s = rng.choice([-1.0, 1.0], size=(nsub, 1, 1))
        tp = np.nan_to_num(stats.ttest_1samp(X * s, 0.0, axis=0).statistic,
                           nan=0.0)
        n_all[p] = float(tfce(absmap(tp)).max())
        n_low[p] = float(tfce(absmap(tp[lo, :])).max())
        if (p + 1) % 250 == 0:
            print('  %s %d/%d' % (nice, p + 1, N_PERM), flush=True)

    p_all = float(pvals(n_all, np.array([e_all.max()]))[0])
    p_low = float(pvals(n_low, np.array([e_low.max()]))[0])
    m_all = pvals(n_all, e_all) < ALPHA
    m_low = np.zeros(tobs.shape, bool)
    m_low[lo, :] = pvals(n_low, e_low) < ALPHA
    fa, ta = np.unravel_index(np.argmax(e_all), e_all.shape)
    fl, tl = np.unravel_index(np.argmax(e_low), e_low.shape)
    print('  %-7s whole plane p = %.6f (peak %.0f Hz %+.3f s, t = %+.2f, %d cells)'
          ' | 1-%.0f Hz p = %.6f (peak %.0f Hz %+.3f s, t = %+.2f, %d cells)'
          % (nice, p_all, freqs[fa], times[ta], tobs[fa, ta], int(m_all.sum()),
             LOWF, p_low, freqs[lo][fl], times[tl], tobs[lo, :][fl, tl],
             int(m_low.sum())))
    store[key] = dict(mean=X.mean(0), t=tobs, m_all=m_all, m_low=m_low)
    rows += [dict(condition=nice, search='whole plane 1-40 Hz, two-sided',
                  p=p_all, cells=int(m_all.sum()), peak_hz=float(freqs[fa]),
                  peak_s=float(times[ta]), peak_t=float(tobs[fa, ta])),
             dict(condition=nice, search='1-%.0f Hz, two-sided' % LOWF,
                  p=p_low, cells=int(m_low.sum()), peak_hz=float(freqs[lo][fl]),
                  peak_s=float(times[tl]), peak_t=float(tobs[lo, :][fl, tl]))]

pd.DataFrame(rows).to_csv(
    os.path.join(OUT, 'tfce_base_contour_twosided.csv'), index=False)

ext = [times[0], times[-1], freqs[0], freqs[-1]]
mlim = np.percentile(np.abs(np.concatenate(
    [store['loss']['mean'].ravel(), store['win']['mean'].ravel()])), 99)
tlim = np.percentile(np.abs(np.concatenate(
    [store['loss']['t'].ravel(), store['win']['t'].ravel()])), 99)

fig, ax = plt.subplots(2, 2, figsize=(7.2, 5.0))
for col, (key, nice) in enumerate((('loss', 'Loss'), ('win', 'Win'))):
    s = store[key]
    im0 = ax[0, col].imshow(s['mean'], origin='lower', aspect='auto', extent=ext,
                            cmap='RdBu_r', vmin=-mlim, vmax=mlim,
                            interpolation='bilinear')
    im1 = ax[1, col].imshow(s['t'], origin='lower', aspect='auto', extent=ext,
                            cmap='RdBu_r', vmin=-tlim, vmax=tlim,
                            interpolation='bilinear')
    for r in (0, 1):
        for m, ls in ((s['m_all'], '--'), (s['m_low'], '-')):
            if m.any():
                ax[r, col].contour(m.astype(float), levels=[0.5], colors='k',
                                   linewidths=0.9, linestyles=ls,
                                   extent=ext, origin='lower')
        ax[r, col].axvline(0.0, color='k', lw=0.6)
        ax[r, col].set_xlabel('Time from outcome (s)', fontsize=7)
        ax[r, col].tick_params(labelsize=6)
        if col == 0:
            ax[r, col].set_ylabel('Frequency (Hz)', fontsize=7)
    ax[0, col].set_title(nice, fontsize=7)
    cb0 = fig.colorbar(im0, ax=ax[0, col], fraction=0.045, pad=0.02)
    cb0.set_label('Power change (z)', fontsize=6)
    cb0.ax.tick_params(labelsize=5)
    cb1 = fig.colorbar(im1, ax=ax[1, col], fraction=0.045, pad=0.02)
    cb1.set_label('t', fontsize=6)
    cb1.ax.tick_params(labelsize=5)

for lab, a in zip('ABCD', [ax[0, 0], ax[0, 1], ax[1, 0], ax[1, 1]]):
    a.text(-0.16, 1.06, lab, transform=a.transAxes, fontsize=8,
           fontweight='bold', va='top', ha='left')

fig.subplots_adjust(left=0.08, right=0.93, top=0.92, bottom=0.09,
                    hspace=0.42, wspace=0.36)
for e in ('pdf', 'png'):
    fig.savefig(os.path.join(OUT, 'fig_s12_twosided.' + e), dpi=400)
plt.close(fig)
print('\nwrote fig_s12_twosided.pdf/.png and tfce_base_contour_twosided.csv in %s'
      % OUT)
