#!/usr/bin/env python
"""Is pre-choice beta really pre-choice?  Causal filter control.

The 19-25 Hz FIR used for the beta envelope is 179 taps, 0.699 s, so a
zero-phase filter spreads energy about 0.35 s either side of an event and a
120 ms pre-choice window cannot exclude activity after the response.  This
replicates the original beta pipeline (wof_risk_analysis.py) and changes exactly
one thing: phase='minimum', a causal filter with no backward leakage.

Tested per participant and then across participants, so no R is needed:
  1. window-mean beta on safe versus risky trials, paired across participants
  2. within-participant point-biserial correlation of beta with the choice

Reads the source data tree read-only.  Writes only under ${WOF_WORK}/.
"""
import os, sys, glob
import numpy as np, pandas as pd
import mne
from scipy import stats
from scipy.stats import zscore
import os as _os, sys as _sys
_r = _os.path.dirname(_os.path.abspath(__file__))
while not _os.path.exists(_os.path.join(_r, 'config.py')) \
        and _r != _os.path.dirname(_r):
    _r = _os.path.dirname(_r)
_sys.path.insert(0, _r)
from config import SUMMED_BIPOLAR


ROOT = '${WOF_WORK}'
OUT  = os.path.join(ROOT, 'wof_revision', 'derivatives', 'beta_causal_control')
if not os.path.realpath(OUT).startswith(ROOT + os.sep):
    sys.exit('refusing to write outside ' + ROOT)
os.makedirs(OUT, exist_ok=True)

STRIATUM_METADATA = '${WOF_SOURCE}/seeg/metadata/seeg_striatum_electrodes.csv'
PROCESSED_DIR = '${WOF_SOURCE}/wof/analysis/subject_specific'
TRIAL_TABLE = os.path.join(ROOT, 'wof_revision', 'derivatives',
                           'trial_table', 'trial_table.csv')

TARGET_SFREQ = 256
L_FREQ, H_FREQ = 19, 25
EPOCH_TMIN, EPOCH_TMAX = -4.0, 4.0
WINDOWS = [('w%+.2f' % lo, float(lo), float(lo) + 0.12) for lo in np.arange(-0.84, 0.25, 0.06)]
PHASES = ['zero', 'minimum']

meta = pd.read_csv(STRIATUM_METADATA)
idcol = next((c for c in meta.columns if c.lower() in
              ('seeg_id', 'subject', 'id')), None)
ccol = next((c for c in meta.columns if 'contact' in c.lower()), None)
if idcol is None or ccol is None:
    sys.exit('metadata columns are %s; cannot find id and contact'
             % list(meta.columns))
print('metadata: id=%s contact=%s, %d rows' % (idcol, ccol, len(meta)))

tt = pd.read_csv(TRIAL_TABLE)
tt = tt[tt.session == tt.groupby('subject').session.transform('min')]

filt_info, rows = {}, []
subjects = sorted(set(meta[idcol].astype(str)))
for subj in subjects:
    sdir = os.path.join(PROCESSED_DIR, subj)
    if not os.path.isdir(sdir):
        continue
    contact = meta.loc[meta[idcol].astype(str) == subj, ccol].values[0]
    for sess in [x for x in sorted(os.listdir(sdir)) if 'day' in x]:
        fn = (sorted(glob.glob(os.path.join(sdir, sess, '*raw.fif'))) + [''])[0]
        if not os.path.exists(fn):
            continue
        raw = mne.io.read_raw_fif(fn, preload=True, verbose='ERROR')
        if raw.info['sfreq'] != TARGET_SFREQ:
            raw.resample(TARGET_SFREQ, npad='auto', verbose='ERROR')
        if subj == SUMMED_BIPOLAR:
            d1 = raw.copy().pick_channels(['LVS1-LVS2']).get_data()
            d2 = raw.copy().pick_channels(['LVS2-LVS3']).get_data()
            raw.add_channels([mne.io.RawArray(
                d1 + d2, mne.create_info(['LVS1-LVS3'], raw.info['sfreq'],
                                         ['eeg']), verbose='ERROR')],
                force_update_info=True)
        if contact not in raw.ch_names:
            print('  %s %s: contact %s absent' % (subj, sess, contact))
            continue
        base = raw.pick_channels([contact])
        for phase in PHASES:
            r = base.copy().filter(l_freq=L_FREQ, h_freq=H_FREQ,
                                   fir_design='firwin', phase=phase,
                                   skip_by_annotation='edge', verbose='ERROR')
            if phase not in filt_info:
                h = mne.filter.create_filter(
                    r.get_data(), r.info['sfreq'], L_FREQ, H_FREQ,
                    method='fir', fir_design='firwin', phase=phase,
                    verbose='ERROR')
                filt_info[phase] = (len(h), len(h) / r.info['sfreq'])
            ae = r.copy().apply_hilbert(envelope=True, verbose='ERROR')
            ae._data = zscore(ae._data, axis=1, ddof=1)
            events, event_id = mne.events_from_annotations(r, verbose='ERROR')
            ep = mne.Epochs(ae, events, event_id, tmin=EPOCH_TMIN,
                            tmax=EPOCH_TMAX, baseline=None, preload=True,
                            verbose='ERROR')
            inv = {v: k for k, v in ep.event_id.items()}
            cond = np.array([inv[c] for c in ep.events[:, 2]])
            trial = (np.asarray(ep.selection) // 3 + 1).astype(int)
            keep = np.array(['spinner' in c for c in cond])
            if not keep.any():
                print('  %s %s: no spinner events; labels %s'
                      % (subj, sess, sorted(set(cond))[:6]))
                continue
            data = ep.get_data()[:, 0, :]
            times = ep.times
            for wname, lo, hi in WINDOWS:
                m = (times >= lo) & (times < hi)
                vals = data[:, m].mean(axis=1)
                for t_, v_ in zip(trial[keep], vals[keep]):
                    rows.append(dict(subject=subj, session=sess, trial=t_,
                                     phase=phase, window=wname, beta=v_))
        print('  %s %s done' % (subj, sess))

if not rows:
    sys.exit('no data extracted')
E = pd.DataFrame(rows)
E = E.merge(tt[['subject', 'session', 'trial', 'chose_high_risk', 'risk']],
            on=['subject', 'session', 'trial'], how='inner')
E = E[E.risk != 'neutral']
E.to_csv(os.path.join(OUT, 'trial_beta_by_phase.csv'), index=False)

lines = ['Causal filter control for pre-choice beta', '=' * 60, '']
for p, (n, dur) in filt_info.items():
    lines.append('  phase=%-8s %4d taps, %.3f s' % (p, n, dur))
lines += ['', '%d trials, %d participants'
          % (E.drop_duplicates(['subject', 'session', 'trial', 'phase',
                                'window']).shape[0] // (len(PHASES) *
                                                        len(WINDOWS)),
             E.subject.nunique()), '']

for wname, lo, hi in WINDOWS:
    for phase in PHASES:
        s = E[(E.window == wname) & (E.phase == phase)]
        per = (s.groupby(['subject', 'chose_high_risk'])['beta'].mean()
               .unstack())
        if per.shape[1] < 2:
            continue
        per = per.dropna()
        diff = per[0] - per[1]          # safe minus risky
        t, pt = stats.ttest_1samp(diff, 0)
        W, pw = stats.wilcoxon(diff)
        rb = []
        for subj, g in s.groupby('subject'):
            if g.chose_high_risk.nunique() == 2 and len(g) >= 10:
                rb.append(stats.pointbiserialr(g.chose_high_risk, g.beta)[0])
        rb = np.asarray(rb)
        tr, ptr = stats.ttest_1samp(rb, 0)
        lines += ['-' * 60,
                  '%s window (%.2f to %.2f s), phase=%s' % (wname, lo, hi, phase),
                  '  safe minus risky: %+.4f, n=%d, t(%d) = %+.2f, p = %.4f, '
                  'Wilcoxon p = %.4f  (%d of %d positive)'
                  % (diff.mean(), len(diff), len(diff) - 1, t, pt, pw,
                     int((diff > 0).sum()), len(diff)),
                  '  beta with choice, within participant: mean r = %+.3f, '
                  'n=%d, t(%d) = %+.2f, p = %.4f'
                  % (rb.mean(), len(rb), len(rb) - 1, tr, ptr), '']

txt = '\n'.join(lines)
print(txt)
with open(os.path.join(OUT, 'summary.txt'), 'w') as fh:
    fh.write(txt + '\n')
print('written: %s' % os.path.join(OUT, 'summary.txt'))
