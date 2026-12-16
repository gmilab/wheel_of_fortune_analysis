#!/usr/bin/env python
"""Region-specific TFR LMERs, memory-safe.

A straightforward implementation converts every subject's TFR to long format
and concatenates, which for an 18-subject region is ~550 million rows and
exhausts available memory. This keeps the data as float32 arrays and builds one small
dataframe per (freq, time) bin instead. Same model, same outputs, same
filenames, so downstream code is unchanged.
"""
import contextlib, io, os, sys, time
import numpy as np, pandas as pd
import mne
from joblib import Parallel, delayed
from pymer4.models import Lmer

TFR_DIR = ('${WOF_WORK}/wof_revision/derivatives/'
           'region_specific_tfrs')
OUTDIR = ('${WOF_WORK}/wof_revision/derivatives/'
          'region_specific_tfr_lmers')
WINDOW = (-1.0, 1.0)
MIN_SUBJECTS = 3
N_JOBS = 24

COMPARISONS = {
    'low_win_lose': ('low_win', 'low_lose'),
    'high_win_lose': ('high_win', 'high_lose'),
    'high_spinner_low_spinner': ('high_spinner', 'low_spinner'),
    'high_win_low_win': ('high_win', 'low_win'),
    'high_lose_low_lose': ('high_lose', 'low_lose'),
}


def fit_model(freq, tim, value, condition, channel, subject, ref):
    if len(value) < 10:
        return None
    d = pd.DataFrame({'value': value, 'condition': condition,
                      'channel': channel, 'subject': subject})
    try:
        m = Lmer('value ~ condition + (1|channel) + (1|subject)', data=d)
        with contextlib.redirect_stdout(io.StringIO()):
            m.fit(summarize=False)
        r = m.summary().to_dict()
        key = 'condition%s' % ref
        return {'freq': freq, 'time': tim,
                'tstat': r['T-stat'][key], 'pval': r['P-val'][key],
                'estimate': r['Estimate'][key],
                'residuals': float(np.abs(m.residuals).mean())}
    except Exception:
        return None


def load_region(roi_dir):
    """Return stacked float32 (N, n_freq, n_time) plus per-row labels."""
    files = sorted(os.listdir(roi_dir))
    blocks, conds, chans, subjs = [], [], [], []
    freqs = times = None
    for f in files:
        t = mne.time_frequency.read_tfrs(os.path.join(roi_dir, f),
                                         verbose=False)
        if isinstance(t, list):
            t = t[0]
        if t.data.shape[1] == 0:
            continue
        if freqs is None:
            freqs, times = np.asarray(t.freqs), np.asarray(t.times)
        inv = {v: k for k, v in t.event_id.items()}
        ep_cond = np.array([inv[e] for e in t.events[:, 2]])
        ch = [c.replace('-', '') for c in t.ch_names]
        subj = f.split('_')[0]
        d = t.data.astype(np.float32)            # (n_ep, n_ch, n_f, n_t)
        n_ep, n_ch = d.shape[0], d.shape[1]
        blocks.append(d.reshape(n_ep * n_ch, d.shape[2], d.shape[3]))
        conds.append(np.repeat(ep_cond, n_ch))
        chans.append(np.tile(np.array(ch, dtype=object), n_ep))
        subjs.append(np.full(n_ep * n_ch, subj, dtype=object))
        del t, d
    if not blocks:
        return None
    return (np.concatenate(blocks, axis=0),
            np.concatenate(conds), np.concatenate(chans),
            np.concatenate(subjs), freqs, times, len(files))


def main():
    only = sys.argv[1:] or None
    rois = sorted(os.listdir(TFR_DIR))
    if only:
        rois = [r for r in rois if any(a in r for a in only)]
    print('[rois] %d to process' % len(rois), flush=True)

    for ri, roi in enumerate(rois, 1):
        roi_dir = os.path.join(TFR_DIR, roi)
        n_files = len(os.listdir(roi_dir))
        if n_files < MIN_SUBJECTS:
            print('[%d/%d] %s: %d subjects, skipping'
                  % (ri, len(rois), roi, n_files), flush=True)
            continue
        todo = [c for c in COMPARISONS
                if not os.path.exists(os.path.join(
                    OUTDIR, c, 'tfr_lmer_%s.csv' % roi))]
        if not todo:
            print('[%d/%d] %s: all comparisons cached'
                  % (ri, len(rois), roi), flush=True)
            continue

        t0 = time.time()
        print('[%d/%d] %s: loading %d subjects'
              % (ri, len(rois), roi, n_files), flush=True)
        loaded = load_region(roi_dir)
        if loaded is None:
            print('   no usable data, skipping', flush=True)
            continue
        data, cond, chan, subj, freqs, times, _ = loaded
        keep_t = (times >= WINDOW[0]) & (times <= WINDOW[1])
        print('   %d rows, %.1f GB, %d freqs x %d times, %.1f min'
              % (data.shape[0], data.nbytes / 1e9, len(freqs),
                 int(keep_t.sum()), (time.time() - t0) / 60), flush=True)

        for comp in todo:
            ev = COMPARISONS[comp]
            m = np.isin(cond, ev)
            if m.sum() < 10 or len(np.unique(cond[m])) < 2:
                print('   %s: not both conditions present, skipping' % comp,
                      flush=True)
                continue
            ref = max(ev)
            sub = data[m]
            c_, h_, s_ = cond[m], chan[m], subj[m]
            t1 = time.time()
            jobs = [delayed(fit_model)(float(freqs[fi]), float(times[ti]),
                                       sub[:, fi, ti], c_, h_, s_, ref)
                    for fi in range(len(freqs))
                    for ti in np.where(keep_t)[0]]
            res = Parallel(n_jobs=N_JOBS)(jobs)
            out = os.path.join(OUTDIR, comp)
            os.makedirs(out, exist_ok=True)
            pd.DataFrame([r for r in res if r]).to_csv(
                os.path.join(out, 'tfr_lmer_%s.csv' % roi), index=False)
            print('   %s: %d fits, %.1f min'
                  % (comp, len(jobs), (time.time() - t1) / 60), flush=True)
            del sub
        del data, cond, chan, subj


if __name__ == '__main__':
    main()
