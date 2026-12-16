#!/usr/bin/env python
"""TFCE on the time-frequency maps, as an alternative to cluster-size
correction.

Why: the Figure 3A beta cluster survives only in a narrow band, 19 to 25 Hz,
p = 0.49 over the whole plane and p = 0.135 over canonical beta. Both of those
numbers depend on an arbitrary cluster-forming threshold (|t| >= 2) as well as
on the band. TFCE integrates over every threshold instead of picking one, so
it removes the threshold choice. It stays permutation-based, so unlike a
Gaussian random field correction it assumes nothing about smoothness, which
matters here because wavelet smoothness varies with frequency.

Uses the SAME permutation maps as the cluster test, so the two procedures are
compared on identical nulls. Refits nothing, writes nothing outside our tree.
"""
import argparse, glob, os, sys, time
import numpy as np
import pandas as pd
from scipy.ndimage import label

D = '${WOF_SOURCE}/wof/analysis/striatum_only_revisedSept2026'
OUT = '${WOF_WORK}/wof_revision/derivatives/tfce_fig3a'

CONTRASTS = {
    'high_spinner vs low_spinner': ('tfr_lmer_high_spinner_low_spinner.csv',
                                    'high_spinner_vs_low_spinner'),
    'low_lose vs low_win':         ('tfr_lmer_low_lose_low_win.csv',
                                    'low_lose_vs_low_win'),
    'low_lose vs high_lose':       ('tfr_lmer_low_lose_high_lose.csv',
                                    'low_lose_vs_high_lose'),
    'low_win vs high_win':         ('tfr_lmer_low_win_high_win.csv',
                                    'low_win_vs_high_win'),
}
MASKS = {'whole plane': None, 'beta 13-30': (13, 30),
         'beta 19-25 (as captioned)': (19, 25)}


def tmap(df):
    p = df.pivot_table(index='time', columns='freq', values='tstat')
    return p


def tfce(t, dh, E, H):
    """One-sided TFCE on a 2D map. t is already oriented so that the effect
    of interest is positive."""
    out = np.zeros(t.shape, dtype=float)
    tmax = float(np.nanmax(t))
    if not np.isfinite(tmax) or tmax <= dh:
        return out
    for h in np.arange(dh, tmax + dh, dh):
        lab, n = label(t >= h)
        if n == 0:
            continue
        sizes = np.bincount(lab.ravel())
        m = lab > 0
        out[m] += (sizes[lab[m]] ** E) * (h ** H) * dh
    return out


def both_sides(t, dh, E, H):
    """Pointwise two-sided TFCE: each cell gets its own polarity."""
    pos = tfce(np.nan_to_num(t, nan=-np.inf), dh, E, H)
    neg = tfce(np.nan_to_num(-t, nan=-np.inf), dh, E, H)
    return np.maximum(pos, neg)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dh', type=float, default=0.1)
    ap.add_argument('--E', type=float, default=0.5)
    ap.add_argument('--H', type=float, default=2.0)
    ap.add_argument('--only', nargs='*', default=None)
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)

    names = args.only or list(CONTRASTS)
    rows = []
    for name in names:
        obs_f, pdir = CONTRASTS[name]
        op = os.path.join(D, obs_f)
        if not os.path.exists(op):
            print('[skip] %s: no %s' % (name, op)); continue
        obs = tmap(pd.read_csv(op))
        pfiles = sorted(glob.glob(os.path.join(D, 'permutations', pdir, '*.csv')))
        print('\n%s\n%s   (%d permutations, map %s)'
              % ('=' * 78, name, len(pfiles), obs.shape), flush=True)
        if not pfiles:
            print('[skip] no permutation maps under %s'
                  % os.path.join(D, 'permutations', pdir)); continue

        freqs = np.asarray(obs.columns, dtype=float)
        times = np.asarray(obs.index, dtype=float)
        obs_tf = both_sides(obs.values, args.dh, args.E, args.H)

        cache = os.path.join(OUT, '%s_nullmax.npz' % pdir)
        if os.path.exists(cache):
            z = np.load(cache)
            nulls = {k: z[k] for k in z.files}
            print('  cached null maxima')
        else:
            nulls = {k: [] for k in MASKS}
            t0 = time.time()
            for i, f in enumerate(pfiles, 1):
                pm = tmap(pd.read_csv(f))
                if pm.shape != obs.shape:
                    sys.exit('[fatal] permutation %s has shape %s, '
                             'observed is %s' % (f, pm.shape, obs.shape))
                pt = both_sides(pm.values, args.dh, args.E, args.H)
                for mname, band in MASKS.items():
                    sel = (slice(None), slice(None)) if band is None else \
                          (slice(None), (freqs >= band[0]) & (freqs <= band[1]))
                    nulls[mname].append(float(np.nanmax(pt[sel])))
                if i % 100 == 0:
                    print('   %d/%d  %.1f min'
                          % (i, len(pfiles), (time.time() - t0) / 60),
                          flush=True)
            nulls = {k: np.asarray(v) for k, v in nulls.items()}
            np.savez(cache, **nulls)

        print('  %-28s %10s %12s %9s   peak at' %
              ('mask', 'obs TFCE', 'null 95th', 'p'))
        for mname, band in MASKS.items():
            if band is None:
                sel_f = np.ones(len(freqs), dtype=bool)
            else:
                sel_f = (freqs >= band[0]) & (freqs <= band[1])
            sub = obs_tf[:, sel_f]
            if not sub.size:
                continue
            o = float(np.nanmax(sub))
            nl = nulls[mname]
            p = (1.0 + int((nl >= o).sum())) / (1.0 + len(nl))
            j = np.unravel_index(int(np.nanargmax(sub)), sub.shape)
            pk_t = times[j[0]]
            pk_f = freqs[sel_f][j[1]]
            pk_tstat = obs.values[j[0], np.where(sel_f)[0][j[1]]]
            print('  %-28s %10.1f %12.1f %9.3f   %+.3f s, %.1f Hz, t = %+.2f'
                  % (mname, o, float(np.percentile(nl, 95)), p,
                     pk_t, pk_f, pk_tstat))
            rows.append(dict(contrast=name, mask=mname, obs_tfce=o,
                             null_p95=float(np.percentile(nl, 95)), p=p,
                             peak_time=pk_t, peak_freq=pk_f,
                             peak_tstat=pk_tstat, n_perm=len(nl)))

    if rows:
        df = pd.DataFrame(rows)
        f = os.path.join(OUT, 'tfce_results.csv')
        df.to_csv(f, index=False)
        print('\n[saved] %s' % f)
        print('\n[note] E=%.2f H=%.2f dh=%.2f, the FSL randomise defaults for '
              '2D.' % (args.E, args.H, args.dh))
        print('[note] the null for a band-restricted mask is the max TFCE '
              'WITHIN that band,')
        print('       matching how fig3a_bandwise.py builds its '
              'cluster-size null.')


if __name__ == '__main__':
    main()
