#!/usr/bin/env python
"""TFCE with the search space restricted to a time window, a band and a sign,
so the pre-choice and post-choice clusters are tested separately.

The map is clipped to the mask BEFORE the TFCE integration, so clusters are
cut at the mask boundary, matching how fig3a_bandwise.py builds its
cluster-size null. Same permutation maps as that script.
"""
import argparse, glob, os, sys, time
import numpy as np
import pandas as pd
from scipy.ndimage import label

D = '${WOF_SOURCE}/wof/analysis/striatum_only_revisedSept2026'
OUT = '${WOF_WORK}/wof_revision/derivatives/tfce_fig3a_v2'
OBS = 'tfr_lmer_high_spinner_low_spinner.csv'
PDIR = 'high_spinner_vs_low_spinner'

# POLARITY, established from the data: risky minus safe beta_z in the
# -0.12 to 0 s window is -0.266, so safe trials carry MORE pre-choice beta.
# This map's pre-choice beta t is positive, therefore positive t means
# low-risk ABOVE high-risk, despite the file being named high_low.
WINDOWS_V2 = {'full epoch +/-1.5': None,
              'plot window -0.5 to 1': (-0.5, 1.0),
              'peri-decision -0.5 to 0.5': (-0.5, 0.5),
              'leave-one-out -0.12 to 0': (-0.12, 0.0)}
BANDS_V2 = {'whole plane 1-40': None, 'beta 13-30': (13, 30),
            'beta 15-30': (15, 30), 'beta 19-25': (19, 25)}
MASKS = {'%s, %s, low > high' % (_w, _b): (_bb, _ww, 'pos')
         for _w, _ww in WINDOWS_V2.items()
         for _b, _bb in BANDS_V2.items()}
MASKS['whole plane, either sign'] = (None, None, 'both')
MASKS['post 0 to 0.6, all freqs, high > low'] = (None, (0.0, 0.6), 'neg')


def tfce(t, dh, E, H):
    out = np.zeros(t.shape, dtype=float)
    tmax = float(np.nanmax(t)) if t.size else 0.0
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


def masked_max(vals, times, freqs, spec, dh, E, H):
    band, win, sign = spec
    fs = np.ones(len(freqs), bool) if band is None else \
        (freqs >= band[0]) & (freqs <= band[1])
    ts = np.ones(len(times), bool) if win is None else \
        (times >= win[0]) & (times <= win[1])
    sub = vals[np.ix_(ts, fs)]
    if sub.size == 0:
        return np.nan, None
    if sign == 'pos':
        tf = tfce(np.nan_to_num(sub, nan=-np.inf), dh, E, H)
    elif sign == 'neg':
        tf = tfce(np.nan_to_num(-sub, nan=-np.inf), dh, E, H)
    else:
        tf = np.maximum(tfce(np.nan_to_num(sub, nan=-np.inf), dh, E, H),
                        tfce(np.nan_to_num(-sub, nan=-np.inf), dh, E, H))
    j = np.unravel_index(int(np.nanargmax(tf)), tf.shape)
    return float(np.nanmax(tf)), (times[ts][j[0]], freqs[fs][j[1]],
                                  sub[j[0], j[1]])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dh', type=float, default=0.1)
    ap.add_argument('--E', type=float, default=0.5)
    ap.add_argument('--H', type=float, default=2.0)
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)

    obs = pd.read_csv(os.path.join(D, OBS)).pivot_table(
        index='time', columns='freq', values='tstat')
    times = np.asarray(obs.index, float)
    freqs = np.asarray(obs.columns, float)
    pfiles = sorted(glob.glob(os.path.join(D, 'permutations', PDIR, '*.csv')))
    print('map %s, %d permutations' % (obs.shape, len(pfiles)))
    print('times %.3f to %.3f s, freqs %.1f to %.1f Hz'
          % (times.min(), times.max(), freqs.min(), freqs.max()))
    if not pfiles:
        sys.exit('[fatal] no permutation maps')

    o = {}
    for name, spec in MASKS.items():
        o[name] = masked_max(obs.values, times, freqs, spec,
                             args.dh, args.E, args.H)

    cache = os.path.join(OUT, 'windows_nullmax.npz')
    if os.path.exists(cache):
        z = np.load(cache); nulls = {k: z[k] for k in z.files}
        print('cached null maxima')
    else:
        nulls = {k: [] for k in MASKS}
        t0 = time.time()
        for i, f in enumerate(pfiles, 1):
            pm = pd.read_csv(f).pivot_table(index='time', columns='freq',
                                            values='tstat')
            if pm.shape != obs.shape:
                sys.exit('[fatal] %s shape %s vs %s' % (f, pm.shape, obs.shape))
            for name, spec in MASKS.items():
                v, _ = masked_max(pm.values, times, freqs, spec,
                                  args.dh, args.E, args.H)
                nulls[name].append(v)
            if i % 200 == 0:
                print('  %d/%d  %.1f min'
                      % (i, len(pfiles), (time.time() - t0) / 60), flush=True)
        nulls = {k: np.asarray(v) for k, v in nulls.items()}
        np.savez(cache, **nulls)

    rows = []
    print('\n  %-38s %9s %10s %8s   peak' % ('mask', 'obs', 'null 95th', 'p'))
    for name in MASKS:
        ov, pk = o[name]
        nl = nulls[name]
        p = (1.0 + int((nl >= ov).sum())) / (1.0 + len(nl))
        print('  %-38s %9.1f %10.1f %8.3f   %+.3f s, %.1f Hz, t = %+.2f'
              % (name, ov, float(np.percentile(nl, 95)), p,
                 pk[0], pk[1], pk[2]))
        rows.append(dict(mask=name, obs_tfce=ov, p=p,
                         null_p95=float(np.percentile(nl, 95)),
                         peak_time=pk[0], peak_freq=pk[1], peak_tstat=pk[2],
                         n_perm=len(nl)))
    f = os.path.join(OUT, 'tfce_windows.csv')
    pd.DataFrame(rows).to_csv(f, index=False)
    print('\n[saved] %s' % f)


if __name__ == '__main__':
    main()
