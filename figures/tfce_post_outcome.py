# Frequency-free TFCE on the outcome-locked maps, post-outcome period only
# (t >= 0), so the pre-outcome mirror of the per-epoch z-scoring cannot
# contribute. The whole 1-40 Hz plane is searched; voxelwise corrected p
# values then say whether the 1-4 Hz response survives a search that was
# never restricted in frequency.
import os
import numpy as np, pandas as pd
from scipy import stats
from scipy.ndimage import label

B = '${WOF_WORK}/wof_revision/derivatives'
SETS = [('epoch-z (Fig 2B/C)', 'tfr_cluster_by_outcome'),
        ('pre-outcome baseline (S12)', 'tfr_cluster_by_outcome_base')]
OUT = os.path.join(B, 'tfce_post_outcome')
DH, EE, HH = 0.1, 0.5, 2.0
N_PERM = 1000
SEED = 20261203
TMIN, LOWF, ALPHA = 0.0, 4.0, 0.05

assert OUT.startswith('${WOF_WORK}/'), 'refusing to write outside own tree'
os.makedirs(OUT, exist_ok=True)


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


def pvals(null, vals):
    ns = np.sort(null)
    cnt = len(ns) - np.searchsorted(ns, vals, side='left')
    return (1.0 + cnt) / (1.0 + len(ns))


rows = []
for setname, folder in SETS:
    D = np.load(os.path.join(B, folder, 'subject_maps.npz'))
    freqs, times = D['freqs'], D['times']
    keep = times >= TMIN
    tt = times[keep]
    lo = freqs <= LOWF
    print('\n%s: %d freqs, %d post-outcome samples (%+.3f to %+.3f s)'
          % (setname, len(freqs), int(keep.sum()), tt.min(), tt.max()))
    for key, nice in (('loss', 'losses'), ('win', 'wins')):
        X = D[key][:, :, keep]
        nsub = X.shape[0]
        tobs = np.nan_to_num(stats.ttest_1samp(X, 0.0, axis=0).statistic, nan=0.0)
        a, b = tfce(tobs), tfce(-tobs)
        E = {'positive only': a, 'both': np.maximum(a, b)}
        rng = np.random.default_rng(SEED)
        null = {'positive only': np.zeros(N_PERM), 'both': np.zeros(N_PERM)}
        for p in range(N_PERM):
            s = rng.choice([-1.0, 1.0], size=(nsub, 1, 1))
            tp = np.nan_to_num(stats.ttest_1samp(X * s, 0.0, axis=0).statistic,
                               nan=0.0)
            pa, pb = tfce(tp), tfce(-tp)
            null['positive only'][p] = float(pa.max())
            null['both'][p] = float(max(pa.max(), pb.max()))
            if (p + 1) % 250 == 0:
                print('  %s %d/%d' % (nice, p + 1, N_PERM), flush=True)
        for sign in ('both', 'positive only'):
            eobs = E[sign]
            obs = float(eobs.max())
            gp = float(pvals(null[sign], np.array([obs]))[0])
            pmap = pvals(null[sign], eobs)
            fi, ti = np.unravel_index(np.argmax(eobs), eobs.shape)
            lsub = pmap[lo, :]
            li, lk = np.unravel_index(np.argmin(lsub), lsub.shape)
            plow, nlow = float(lsub.min()), int((lsub < ALPHA).sum())
            print('  %-8s %-14s global p = %.6f | peak %.0f Hz %+.3f s t = %+.2f'
                  % (nice, sign, gp, freqs[fi], tt[ti], tobs[fi, ti]))
            print('           1-%.0f Hz best corrected p = %.6f at %.0f Hz %+.3f s'
                  ' | %d cells < %.2f'
                  % (LOWF, plow, freqs[lo][li], tt[lk], nlow, ALPHA))
            rows.append(dict(maps=setname, condition=nice, sign=sign,
                             search='whole plane 1-40 Hz, t >= 0',
                             global_p=gp, obs_tfce=obs,
                             peak_hz=float(freqs[fi]), peak_s=float(tt[ti]),
                             peak_t=float(tobs[fi, ti]),
                             low_best_p=plow,
                             low_best_hz=float(freqs[lo][li]),
                             low_best_s=float(tt[lk]),
                             low_cells_sig=nlow,
                             n_subjects=int(nsub), n_perm=N_PERM))

res = pd.DataFrame(rows)
res.to_csv(os.path.join(OUT, 'tfce_post_outcome.csv'), index=False)
with open(os.path.join(OUT, 'summary.txt'), 'w') as fh:
    fh.write('Frequency-free TFCE, post-outcome only (t >= %.2f s)\n' % TMIN)
    fh.write('dh %.2f | E %.1f | H %.1f | %d sign-flips | seed %d\n\n'
             % (DH, EE, HH, N_PERM, SEED))
    fh.write(res.to_string(index=False) + '\n')
print('\nwrote tfce_post_outcome.csv and summary.txt in %s' % OUT)
