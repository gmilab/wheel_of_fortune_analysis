#!/usr/bin/env python
"""
Causal (minimum-phase) filter control analysis
==============================================
Addresses Reviewer 3, comment 1a: "how can outcome responses start 200 ms before
the outcome is revealed?"

Replicates the low-frequency VS pipeline from the original
`wof_striatum_lowfrequency.py`, changing exactly ONE thing: the 1-4 Hz FIR filter
is applied with `phase='minimum'` (causal) instead of the default `phase='zero'`
(zero-phase, acausal). Everything else - resampling, channel selection, Hilbert
envelope, session-wise z-scoring, epoching, LMER - is held identical, so any
difference in the result is attributable to the filter phase alone.

Outputs, for the same contrast, under both filter phases:
  - subject-averaged envelope time courses
  - time-resolved LMER t-statistics
  - an overlay figure and a short text summary

READ/WRITE POLICY
-----------------
This script READS from the source data tree and WRITES ONLY under
`${WOF_WORK}/`. The write path is asserted at startup and every
output goes through `_out()`, which refuses any path outside OUTDIR. Nothing
is written to, moved within, or deleted from the source data tree.

Adrian Aleman, August 2026
"""

import os
import sys
import argparse
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

import mne
from scipy.stats import zscore
from pymer4.models import Lmer
from tqdm import tqdm
import os as _os, sys as _sys
_r = _os.path.dirname(_os.path.abspath(__file__))
while not _os.path.exists(_os.path.join(_r, 'config.py')) \
        and _r != _os.path.dirname(_r):
    _r = _os.path.dirname(_r)
_sys.path.insert(0, _r)
from config import SUMMED_BIPOLAR


# ----------------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------------

# READ-ONLY inputs (the source data tree)
STRIATUM_METADATA = '${WOF_SOURCE}/seeg/metadata/seeg_striatum_electrodes.csv'
PROCESSED_DIR = '${WOF_SOURCE}/seeg/analysis/wof/analysis/subject_specific'

# WRITE target (the working tree only)
OUTDIR = '${WOF_WORK}/wof_revision/derivatives/causal_filter_control'

TARGET_SFREQ = 256
L_FREQ, H_FREQ = 1, 4

# Contrast to test. Condition labels are '<risk>_<event>' as written by
# wof_process_eeg.py, e.g. 'low_lose', 'low_win', 'high_lose', 'high_win'.
CONTRAST = ('low_lose', 'low_win')

# Epoching. The original script used tmin=-4, tmax=4. We keep that for the
# envelope extraction (so edge behaviour matches), then restrict the LMER to a
# window around the event to keep runtime sane.
EPOCH_TMIN, EPOCH_TMAX = -4.0, 4.0
LMER_TMIN, LMER_TMAX = -1.0, 1.5

# Decimation factor for the LMER only (1 = every sample at TARGET_SFREQ).
# 4 gives 64 Hz resolution, which is far finer than a 1-4 Hz envelope can
# resolve and cuts model count ~4x.
LMER_DECIM = 4

PHASES = ['zero', 'minimum']


# ----------------------------------------------------------------------------
# Write guard
# ----------------------------------------------------------------------------

def _assert_safe_outdir():
    real = os.path.realpath(OUTDIR)
    if not real.startswith('${WOF_WORK}/'):
        sys.exit(f'REFUSING TO RUN: output directory {real} is outside '
                 '${WOF_WORK}/')
    os.makedirs(real, exist_ok=True)
    return real


def _out(*parts):
    """Build an output path, refusing anything outside OUTDIR."""
    path = os.path.realpath(os.path.join(OUTDIR, *parts))
    if not path.startswith(os.path.realpath(OUTDIR)):
        raise RuntimeError(f'Refusing to write outside OUTDIR: {path}')
    os.makedirs(os.path.dirname(path), exist_ok=True)
    return path


# ----------------------------------------------------------------------------
# Extraction
# ----------------------------------------------------------------------------

def extract_subject(subj, vs_contact, phase, filter_info):
    """Extract the low-frequency envelope for one subject under one filter phase."""
    subj_dir = os.path.join(PROCESSED_DIR, subj)
    if not os.path.exists(subj_dir):
        print(f'  [{subj}] no processed directory, skipping')
        return None

    sessions = [x for x in os.listdir(subj_dir) if 'day' in x]
    sess_frames = []

    for sess in sessions:
        raw_fname = os.path.join(subj_dir, sess, f'{subj}_{sess}_wof_raw.fif')
        if not os.path.exists(raw_fname):
            print(f'  [{subj} {sess}] no raw file, skipping')
            continue

        raw = mne.io.read_raw_fif(raw_fname, preload=True, verbose='ERROR')

        if raw.info['sfreq'] != TARGET_SFREQ:
            raw.resample(TARGET_SFREQ, npad='auto', verbose='ERROR')

        # Same manual channel reconstruction as the original script
        if subj == SUMMED_BIPOLAR:
            d1 = raw.copy().pick_channels(['LVS1-LVS2']).get_data()
            d2 = raw.copy().pick_channels(['LVS2-LVS3']).get_data()
            raw.add_channels(
                [mne.io.RawArray(d1 + d2,
                                 mne.create_info(['LVS1-LVS3'],
                                                 raw.info['sfreq'], ['eeg']),
                                 verbose='ERROR')],
                force_update_info=True)

        if vs_contact not in raw.ch_names:
            print(f'  [{subj} {sess}] contact {vs_contact} absent, skipping')
            continue

        raw.pick_channels([vs_contact])

        # ---- THE ONLY MANIPULATED STEP ----
        try:
            raw.filter(l_freq=L_FREQ, h_freq=H_FREQ, fir_design='firwin',
                       phase=phase, skip_by_annotation='edge', verbose='ERROR')
        except ValueError:
            # Older MNE builds require an explicit causal window for minimum phase
            raw.filter(l_freq=L_FREQ, h_freq=H_FREQ, fir_design='firwin',
                       phase=phase, fir_window='hamming',
                       skip_by_annotation='edge', verbose='ERROR')

        # Record the realised filter length once, for the Methods text
        if phase not in filter_info:
            fir = mne.filter.create_filter(
                raw.get_data(), raw.info['sfreq'], l_freq=L_FREQ, h_freq=H_FREQ,
                method='fir', fir_design='firwin', phase=phase, verbose='ERROR')
            filter_info[phase] = {
                'n_taps': len(fir),
                'duration_s': len(fir) / raw.info['sfreq'],
            }

        env = raw.copy().apply_hilbert(envelope=True, verbose='ERROR')
        env._data = zscore(env._data, axis=1, ddof=1)

        events, event_id = mne.events_from_annotations(raw, verbose='ERROR')
        epochs = mne.Epochs(env, events, event_id, tmin=EPOCH_TMIN,
                            tmax=EPOCH_TMAX, baseline=None, preload=True,
                            verbose='ERROR')

        df = epochs.to_data_frame(scalings={'eeg': 1}, long_format=False)
        df.rename(columns={vs_contact: 'envelope'}, inplace=True)
        df['subject'] = subj
        df['session'] = sess
        df['phase'] = phase
        sess_frames.append(df)

    if not sess_frames:
        return None
    return pd.concat(sess_frames, ignore_index=True)


# ----------------------------------------------------------------------------
# Time-resolved LMER
# ----------------------------------------------------------------------------

def run_lmer(df, phase):
    """Fit envelope ~ condition + (1|subject) at each timepoint."""
    d = df[df['condition'].isin(CONTRAST)].copy()
    d = d[(d['time'] >= LMER_TMIN) & (d['time'] <= LMER_TMAX)]

    times = np.sort(d['time'].unique())[::LMER_DECIM]
    ref_level = max(CONTRAST)  # matches the original script's convention

    results = []
    for t in tqdm(times, desc=f'  LMER ({phase})'):
        td = d[d['time'] == t]
        if td['subject'].nunique() < 3:
            continue
        try:
            model = Lmer('envelope ~ condition + (1|subject)', data=td)
            model.fit(summarize=False)
            s = model.summary().reset_index()
            row = s.loc[s['index'] == f'condition{ref_level}']
            if row.empty:
                continue
            results.append({
                'phase': phase,
                'time': t,
                'estimate': row['Estimate'].values[0],
                'se': row['SE'].values[0] if 'SE' in row else np.nan,
                'ci_lower': row['2.5_ci'].values[0] if '2.5_ci' in row else np.nan,
                'ci_upper': row['97.5_ci'].values[0] if '97.5_ci' in row else np.nan,
                'df': row['DF'].values[0] if 'DF' in row else np.nan,
                'tstat': row['T-stat'].values[0],
                'pvalue': row['P-val'].values[0],
            })
        except Exception as exc:
            print(f'    LMER failed at t={t:.3f}: {exc}')
    return pd.DataFrame(results)


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--skip-extraction', action='store_true',
                    help='reuse cached envelopes in OUTDIR')
    args = ap.parse_args()

    outdir = _assert_safe_outdir()
    print(f'Reading from : {PROCESSED_DIR}  (read-only)')
    print(f'Writing to   : {outdir}')

    meta = pd.read_csv(STRIATUM_METADATA)
    subjects = meta['seeg_id'].unique()
    filter_info = {}

    all_env = {}
    for phase in PHASES:
        cache = _out(f'envelopes_{phase}.csv')
        if args.skip_extraction and os.path.exists(cache):
            print(f'[{phase}] loading cached envelopes')
            all_env[phase] = pd.read_csv(cache)
            continue

        print(f'[{phase}] extracting envelopes')
        frames = []
        for subj in subjects:
            contact = meta.loc[meta['seeg_id'] == subj, 'vs_contact'].values[0]
            df = extract_subject(subj, contact, phase, filter_info)
            if df is not None:
                frames.append(df)
        env = pd.concat(frames, ignore_index=True)
        env.to_csv(cache, index=False)
        all_env[phase] = env

    # ---- LMER under both phases ----
    lmer_frames = []
    for phase in PHASES:
        cache = _out(f'lmer_{phase}_{CONTRAST[0]}_{CONTRAST[1]}.csv')
        if os.path.exists(cache):
            print(f'[{phase}] loading cached LMER results')
            lmer_frames.append(pd.read_csv(cache))
        else:
            res = run_lmer(all_env[phase], phase)
            res.to_csv(cache, index=False)
            lmer_frames.append(res)
    lmer = pd.concat(lmer_frames, ignore_index=True)

    # ---- Figure ----
    plt.rcParams.update({'font.size': 12})
    fig, axes = plt.subplots(2, 2, figsize=(13, 8), sharex=True)

    for col, phase in enumerate(PHASES):
        env = all_env[phase]
        env = env[env['condition'].isin(CONTRAST)]
        env = env[(env['time'] >= LMER_TMIN) & (env['time'] <= LMER_TMAX)]
        subj_mean = (env.groupby(['subject', 'condition', 'time'])
                        .mean(numeric_only=True).reset_index())

        ax = axes[0, col]
        sns.lineplot(data=subj_mean, x='time', y='envelope', hue='condition',
                     hue_order=list(CONTRAST), errorbar=('se', 1), ax=ax)
        ax.axvline(0, color='k', ls='--', lw=1)
        ax.set_title(f"phase='{phase}'"
                     + (' (original)' if phase == 'zero' else ' (causal control)'))
        ax.set_ylabel('Envelope (z)')
        sns.despine(ax=ax)

        ax = axes[1, col]
        sub = lmer[lmer['phase'] == phase]
        ax.plot(sub['time'], sub['tstat'], color='k')
        sig = sub[sub['pvalue'] < 0.05]
        ax.scatter(sig['time'], sig['tstat'], color='crimson', s=12,
                   label='p < 0.05 (uncorrected)')
        ax.axvline(0, color='k', ls='--', lw=1)
        ax.axhline(0, color='gray', lw=0.8)
        ax.set_xlabel('Time (s)')
        ax.set_ylabel('LMER t')
        ax.legend(frameon=False, fontsize=9)
        sns.despine(ax=ax)

    fig.suptitle(f'Zero-phase vs causal filtering: {CONTRAST[0]} vs {CONTRAST[1]}',
                 fontsize=14)
    fig.tight_layout()
    fig.savefig(_out('causal_filter_control.png'), dpi=300)
    print('figure written')

    # ---- Text summary ----
    lines = ['Causal filter control analysis', '=' * 40, '',
             f'Contrast: {CONTRAST[0]} vs {CONTRAST[1]}',
             f'Band: {L_FREQ}-{H_FREQ} Hz, FIR (firwin), sfreq {TARGET_SFREQ} Hz', '']

    for phase, info in filter_info.items():
        lines.append(f"phase='{phase}': {info['n_taps']} taps "
                     f"({info['duration_s']:.2f} s)")
    lines.append('')

    for phase in PHASES:
        sub = lmer[lmer['phase'] == phase]
        pre = sub[(sub['time'] < 0) & (sub['pvalue'] < 0.05)]
        post = sub[(sub['time'] >= 0) & (sub['pvalue'] < 0.05)]
        lines.append(f"phase='{phase}':")
        lines.append(f'  earliest significant sample: '
                     f'{sub[sub["pvalue"] < 0.05]["time"].min():.3f} s'
                     if (sub['pvalue'] < 0.05).any() else
                     '  no significant samples (uncorrected)')
        lines.append(f'  significant samples before t=0: {len(pre)}')
        lines.append(f'  significant samples after  t=0: {len(post)}')
        if not post.empty:
            peak = post.loc[post['tstat'].abs().idxmax()]
            lines.append(f'  peak post-event t = {peak["tstat"]:.2f} '
                         f'at {peak["time"]:.3f} s (p = {peak["pvalue"]:.4g})')
        lines.append('')

    lines.append('NOTE: p-values above are uncorrected. This control asks whether')
    lines.append('the effect survives causal filtering, not whether it survives')
    lines.append('correction for multiple comparisons - that is a separate step.')

    with open(_out('summary.txt'), 'w') as f:
        f.write('\n'.join(lines))
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
