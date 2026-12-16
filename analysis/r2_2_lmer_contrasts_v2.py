#!/usr/bin/env python
"""
R2.2 contrasts, trial-level LMER + permutation correction  (v2)
==============================================================
v2 CHANGE - CONDITION LABELS NOW COME FROM THE BEHAVIOURAL FILE
---------------------------------------------------------------
The epoch annotations written by wof_process_eeg.py take the RISK label from
the behavioural file but the WIN/LOSE label from the trigger stream. Checked
trial by trial, those two sources disagree for two participants: P03
(54% of outcome labels agree) and P09 (66%). All others agree on 100%
of trials. 80 of 1225 outcome trials are affected, concentrated in the small
conditions: 24 of 54 high-risk wins are actually losses, and 19 of 100
low-risk losses are actually wins.

Cause: P09's triggers have bits 1 and 16 stuck high, so every value contains
'stim_result_win' and the parser's win-first if/elif labels everything a win;
P03 has 102 outcome triggers for 100 trials.

This version therefore derives `condition` as risk + '_' + win/lose from the
behavioural record, using the trigger stream only for TIMING - which is what
it is reliable for, and consistent with how the risk label is already handled.
Set USE_BEHAVIOURAL_LABELS = False to reproduce the original behaviour.
Reviewer 2, comment 2 asks for two contrasts on the low-frequency signal:
  (1) low-risk loss vs high-risk loss   - partly addressed (Fig 2E/2F)
  (2) low-risk loss vs high-risk WIN    - not addressed; both are
      counterfactual-rich but opposite in valence, so it separates a
      counterfactual account from a valence/salience account.

The earlier version of this used a participant-mean paired permutation test
because pymer4 was unavailable. It is now available in the shared lab environment, so this redoes the contrasts with the model the manuscript
actually uses:

    Lmer('amplitude_envelope_normalized ~ condition + (1|subject)')

fitted separately at each timepoint on TRIAL-LEVEL data, exactly as in
wof_striatum_lowfrequency.py - but with the multiple-comparison correction that
script omits.

CORRECTION
----------
Condition labels are shuffled within participant at the EPOCH level (so every
timepoint of a trial keeps the same label), the whole timecourse of LMERs is
refitted, and clusters are formed at |t| >= 2 as in wof_striatum_tfr.py.

Two nulls are reported:
  MAX    - largest cluster per permutation. Standard FWER control.
  POOLED - every cluster from every permutation, as coded in
           wof_striatum_tfr.py line ~356. More liberal; reported so the
           numbers are comparable with the published ones.

RUNTIME
-------
n_timepoints x (1 + n_permutations) model fits. At 64 Hz over -0.5 to 1.0 s
that is 97 x 201 = ~19,500 fits per contrast, parallelised with joblib.
Expect roughly 10-30 min per contrast on an idle node. Use --quick to smoke
test with 20 permutations first.

READ/WRITE POLICY
-----------------
Reads the source data tree; writes ONLY under ${WOF_WORK}/.

Run in the shared lab environment:
  ${WOF_PYTHON}/miniconda3/envs/seeg_analysis/bin/python r2_2_lmer_contrasts.py

Adrian Aleman, September 2026
"""

import os
import re
import glob
import sys
import argparse
import contextlib
import io
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from scipy.stats import zscore
from joblib import Parallel, delayed
import mne
from pymer4.models import Lmer

# ---------------------------------------------------------------------------

STRIATUM_METADATA = '${WOF_SOURCE}/seeg/metadata/seeg_striatum_electrodes.csv'
PROCESSED_DIR = '${WOF_SOURCE}/wof/analysis/subject_specific'
OUTDIR = '${WOF_WORK}/wof_revision/derivatives/r2_2_lmer_v2'

TARGET_SFREQ = 256
L_FREQ, H_FREQ = 1, 4          # verified empirically (identify_band.py)
EPOCH_TMIN, EPOCH_TMAX = -4.0, 4.0
ANALYSIS_TMIN, ANALYSIS_TMAX = -0.5, 1.0
DECIM = 4                      # -> 64 Hz; far finer than a 1-4 Hz envelope
T_THRESHOLD = 2.0              # cluster-forming, as wof_striatum_tfr.py
N_PERMUTATIONS = 1000          # matched to the original TFR re-runs
N_JOBS = 16

TRIAL_TABLE = ('${WOF_WORK}/wof_revision/derivatives/trial_table/'
               'trial_table.csv')
USE_BEHAVIOURAL_LABELS = True

CONTRASTS = [
    ('low_lose_vs_high_lose', 'low_lose', 'high_lose'),
    ('low_lose_vs_high_win',  'low_lose', 'high_win'),
    # Fig 2A contrast, added so the time-resolved result can be compared
    # like-for-like with the TFR analysis.
    ('low_lose_vs_low_win',   'low_lose', 'low_win'),
]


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



def get_contact(raw, contact, subj):
    """Return raw picked to `contact`, reconstructing a spanning bipolar
    derivation when the named channel is not recorded.

    Some VS contacts in the metadata span two electrode steps (e.g.
    P12's LVS1-LVS3), which is not a recorded channel. It is the sum of
    the two adjacent bipolar pairs: LVS1-LVS3 = (LVS1-LVS2) + (LVS2-LVS3).
    Returns None if the contact cannot be formed, and the caller must report
    the skip rather than dropping the participant silently.
    """
    if contact in raw.ch_names:
        return raw.copy().pick_channels([contact])
    m = re.match(r'^([A-Za-z0-9]*?)(\d+)-([A-Za-z0-9]*?)(\d+)$', contact)
    if m and m.group(1) == m.group(3) and int(m.group(4)) - int(m.group(2)) == 2:
        stem, a, c = m.group(1), int(m.group(2)), int(m.group(4))
        b = a + 1
        p1, p2 = f'{stem}{a}-{stem}{b}', f'{stem}{b}-{stem}{c}'
        if p1 in raw.ch_names and p2 in raw.ch_names:
            d = (raw.copy().pick_channels([p1]).get_data() +
                 raw.copy().pick_channels([p2]).get_data())
            out = raw.copy().pick_channels([p1])
            out._data = d
            out.rename_channels({p1: contact})
            print(f'    [{subj}] {contact} not recorded - reconstructed as '
                  f'{p1} + {p2}')
            return out
    print(f'    [{subj}] WARNING: contact {contact!r} not found and cannot be '
          f'reconstructed - PARTICIPANT SKIPPED')
    return None

# ---------------------------------------------------------------------------
# Envelope extraction (replicates wof_striatum_lowfrequency.py)
# ---------------------------------------------------------------------------

def extract_subject(subj, contact):
    subj_dir = os.path.join(PROCESSED_DIR, subj)
    if not os.path.isdir(subj_dir):
        return None
    frames = []
    # One session per participant: P20 has two
    # complete sessions; the first is used so every participant contributes
    # equally and the random-effects structure stays simple.
    sessions = sorted(x for x in os.listdir(subj_dir) if 'day' in x)[:1]
    for sess in sessions:
        raw_fname = os.path.join(subj_dir, sess, f'{subj}_{sess}_wof_annotated-raw.fif')
        if not os.path.exists(raw_fname):
            continue
        raw = mne.io.read_raw_fif(raw_fname, preload=True, verbose='ERROR')
        if raw.info['sfreq'] != TARGET_SFREQ:
            raw.resample(TARGET_SFREQ, npad='auto', verbose='ERROR')
        picked = get_contact(raw, contact, subj)
        if picked is None:
            continue
        raw = picked
        raw.filter(l_freq=L_FREQ, h_freq=H_FREQ, fir_design='firwin',
                   skip_by_annotation='edge', verbose='ERROR')
        env = raw.copy().apply_hilbert(envelope=True, verbose='ERROR')
        # Normalise over the TASK PERIOD only. Z-scoring across the whole
        # recording lets drift or artifact outside the task inflate the
        # standard deviation and compress the task signal - P20's
        # envelope came out at sd 0.36 against ~1.0 for everyone else before
        # this change.
        try:
            _ev, _ = mne.events_from_annotations(raw, verbose='ERROR')
            if len(_ev):
                lo = max(0, _ev[:, 0].min() - int(5 * raw.info['sfreq']))
                hi = min(env._data.shape[1],
                         _ev[:, 0].max() + int(5 * raw.info['sfreq']))
                seg = env._data[:, lo:hi]
            else:
                seg = env._data
        except Exception:
            seg = env._data
        env._data = ((env._data - seg.mean(axis=1, keepdims=True)) /
                     seg.std(axis=1, ddof=1, keepdims=True))

        events, event_id = mne.events_from_annotations(raw, verbose='ERROR')
        inv = {v: k for k, v in event_id.items()}
        conds = np.array([inv[c] for c in events[:, 2]])
        fams = np.array(['outcome' if (c.endswith('_win') or
                                       c.endswith('_lose'))
                         else 'selection' if c.endswith('_selection')
                         else 'spinner' if c.endswith('_spinner')
                         else 'other' for c in conds])
        # Trial number = running count within an event family, in time order.
        trial_of_event = np.full(len(events), -1, dtype=int)
        for fam in ('outcome', 'selection'):
            idx = np.where(fams == fam)[0]
            trial_of_event[idx] = np.arange(1, len(idx) + 1)

        epochs = mne.Epochs(env, events, event_id, tmin=EPOCH_TMIN,
                            tmax=EPOCH_TMAX, baseline=None, preload=True,
                            verbose='ERROR')
        kept = epochs.selection
        df = epochs.to_data_frame(scalings={'eeg': 1, 'seeg': 1})
        df.rename(columns={contact: 'envelope'}, inplace=True)

        mapping = pd.DataFrame({'epoch': np.sort(df['epoch'].unique()),
                                'trial': trial_of_event[kept],
                                'family': fams[kept]})
        df = df.merge(mapping, on='epoch', how='left')
        df['subject'] = subj
        df['session'] = sess
        df['epoch_uid'] = subj + '_' + sess + '_' + df['epoch'].astype(str)
        frames.append(df[['subject', 'session', 'trial', 'family',
                          'epoch_uid', 'condition', 'time', 'envelope']])
    return pd.concat(frames, ignore_index=True) if frames else None


# ---------------------------------------------------------------------------
# One timepoint
# ---------------------------------------------------------------------------

def fit_timepoint(tdf, ref_level):
    """Return the t-statistic for the condition effect, or nan."""
    try:
        with contextlib.redirect_stdout(io.StringIO()), \
             contextlib.redirect_stderr(io.StringIO()):
            m = Lmer('envelope ~ condition + (1|subject)', data=tdf)
            m.fit(summarize=False)
            s = m.summary()
        key = f'condition{ref_level}'
        if key not in s.index:
            return np.nan
        return float(s.loc[key, 'T-stat'])
    except Exception:
        return np.nan


def timecourse(df, times, ref_level, n_jobs):
    parts = {t: g for t, g in df.groupby('time')}
    out = Parallel(n_jobs=n_jobs, backend='loky')(
        delayed(fit_timepoint)(parts[t], ref_level) for t in times)
    return np.array(out, dtype=float)


def cluster_sizes_1d(tvals):
    th = np.nan_to_num(np.where(np.abs(tvals) >= T_THRESHOLD, tvals, 0))
    mask = th != 0
    out, start = [], None
    for i, v in enumerate(mask):
        if v and start is None:
            start = i
        elif not v and start is not None:
            out.append((i - start, np.arange(start, i)))
            start = None
    if start is not None:
        out.append((len(mask) - start, np.arange(start, len(mask))))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--quick', action='store_true',
                    help='20 permutations, for a smoke test')
    ap.add_argument('--skip-extraction', action='store_true')
    ap.add_argument('--n-jobs', type=int, default=N_JOBS)
    ap.add_argument('--contrasts', default=None,
                    help='comma-separated subset of contrast names')
    args = ap.parse_args()

    n_perm = 20 if args.quick else N_PERMUTATIONS
    outdir = _assert_safe_outdir()
    print(f'Reading : {PROCESSED_DIR}  (read-only)')
    print(f'Writing : {outdir}')
    print(f'Model   : envelope ~ condition + (1|subject), per timepoint')
    print(f'Band    : {L_FREQ}-{H_FREQ} Hz | window {ANALYSIS_TMIN} to '
          f'{ANALYSIS_TMAX} s | decim {DECIM}')
    print(f'Perms   : {n_perm} | cluster-forming |t| >= {T_THRESHOLD}')
    print(f'Labels  : {"BEHAVIOURAL file" if USE_BEHAVIOURAL_LABELS else "trigger annotations"}\n')

    cache = _out('envelopes.csv')
    if args.skip_extraction and os.path.exists(cache):
        env = pd.read_csv(cache)
        print('Loaded cached envelopes')
    else:
        meta = pd.read_csv(STRIATUM_METADATA)
        frames = []
        on_disk = sorted(
            d for d in os.listdir(PROCESSED_DIR)
            if os.path.isdir(os.path.join(PROCESSED_DIR, d))
            and glob.glob(os.path.join(PROCESSED_DIR, d, '*',
                                       '*_wof_annotated-raw.fif')))
        subjects = [s_ for s_ in on_disk if s_ in set(meta['seeg_id'])]
        missing = [s_ for s_ in on_disk if s_ not in set(meta['seeg_id'])]
        if missing:
            print(f'  no VS contact listed, skipped: {missing}')
        print(f'  {len(subjects)} participants with annotated raw data\n')
        for subj in subjects:
            contact = meta.loc[meta['seeg_id'] == subj, 'vs_contact'].values[0]
            d = extract_subject(subj, contact)
            if d is not None:
                frames.append(d)
                print(f'  {subj}: {d["epoch_uid"].nunique()} epochs')
        if not frames:
            sys.exit('No data extracted.')
        env = pd.concat(frames, ignore_index=True)
        env.to_csv(cache, index=False)

    # ---- relabel conditions from the behavioural record ----
    if USE_BEHAVIOURAL_LABELS:
        if not os.path.exists(TRIAL_TABLE):
            sys.exit(f'Trial table not found: {TRIAL_TABLE}')
        tt = pd.read_csv(TRIAL_TABLE)[['subject', 'session', 'trial',
                                       'risk', 'win_lose']]
        before = len(env)
        env = env[env['family'] == 'outcome'].merge(
            tt, on=['subject', 'session', 'trial'], how='inner')
        env['condition_trigger'] = env['condition']
        env['condition'] = (env['risk'] + '_' +
                            env['win_lose'].replace({'loss': 'lose'}))
        changed = (env['condition'] != env['condition_trigger'])
        n_tr = env.drop_duplicates(['subject', 'session', 'trial'])
        n_ch = n_tr[n_tr['condition'] != n_tr['condition_trigger']]

        # GUARD. Risk comes from the behavioural file in BOTH pipelines, so a
        # risk-label disagreement can only mean the trial numbering is
        # misaligned - it is never a legitimate relabelling. Any participant
        # showing one is dropped rather than silently analysed against the
        # wrong behavioural rows. This check is what caught the stray-trigger
        # bug in September 2026.
        risk_trig = n_tr['condition_trigger'].str.rsplit('_', n=1).str[0]
        risk_beh = n_tr['risk']
        bad = n_tr.loc[risk_trig.values != risk_beh.values, 'subject']
        if len(bad):
            for subj, n in bad.value_counts().items():
                print(f'  ⚠ {subj}: {n} trials where the RISK label '
                      f'disagrees - DROPPED (misalignment, not relabelling)')
            env = env[~env['subject'].isin(bad.unique())]
            n_tr = n_tr[~n_tr['subject'].isin(bad.unique())]
            n_ch = n_ch[~n_ch['subject'].isin(bad.unique())]
        else:
            print('  risk labels agree for every participant')
        print(f'\nRELABELLED FROM BEHAVIOURAL FILE')
        print(f'  outcome trials matched: {len(n_tr)}')
        print(f'  trials whose label changed: {len(n_ch)}')
        if len(n_ch):
            for subj, g in n_ch.groupby('subject'):
                print(f'    {subj}: {len(g)} trials')
            print('  was -> is:')
            for (a, b), n in (n_ch.groupby(['condition_trigger', 'condition'])
                              .size().sort_values(ascending=False).items()):
                print(f'    {a:14s} -> {b:14s} {n}')
        print(f'  rows kept: {len(env)} of {before} '
              f'(non-outcome events dropped)')

    env['time'] = env['time'].round(6)
    env = env[(env['time'] >= ANALYSIS_TMIN) & (env['time'] <= ANALYSIS_TMAX)]
    all_times = np.sort(env['time'].unique())
    times = all_times[::DECIM]
    env = env[env['time'].isin(times)]
    print(f'{env["subject"].nunique()} participants, {len(times)} timepoints\n')

    lines = ['R2.2 contrasts - trial-level LMER with permutation correction',
             '=' * 66, '',
             'Model: envelope ~ condition + (1|subject), fitted per timepoint',
             f'Band {L_FREQ}-{H_FREQ} Hz, window {ANALYSIS_TMIN} to '
             f'{ANALYSIS_TMAX} s, {len(times)} timepoints',
             f'Cluster-forming |t| >= {T_THRESHOLD}, {n_perm} permutations',
             '(labels shuffled within participant at the trial level)',
             f'Condition labels from: '
             f'{"the behavioural record" if USE_BEHAVIOURAL_LABELS else "trigger annotations"}',
             '']
    rows = []

    selected = ([c for c in CONTRASTS if c[0] in args.contrasts.split(',')]
                if args.contrasts else CONTRASTS)
    for name, ca, cb in selected:
        print('=' * 66)
        print(name)
        print('=' * 66)
        d = env[env['condition'].isin([ca, cb])].copy()
        counts = (d.groupby(['subject', 'condition'])['epoch_uid']
                  .nunique().unstack(fill_value=0))
        both = counts[(counts.get(ca, 0) > 0) & (counts.get(cb, 0) > 0)].index
        d = d[d['subject'].isin(both)]
        print(f'  participants with both conditions: {len(both)}')
        print(f'  trials: {ca} {counts.loc[both, ca].sum()}, '
              f'{cb} {counts.loc[both, cb].sum()}')
        if len(both) < 5:
            lines += [f'{name}: only {len(both)} participants, not tested', '']
            continue

        ref = max(ca, cb)   # pymer4 treatment coding, alphabetical reference
        print('  fitting observed timecourse ...', flush=True)
        t_obs = timecourse(d, times, ref, args.n_jobs)
        nan_frac = np.isnan(t_obs).mean()
        if nan_frac > 0:
            print(f'  WARNING: {nan_frac:.1%} of timepoints failed to fit')

        obs_clusters = sorted(cluster_sizes_1d(t_obs), key=lambda x: -x[0])

        # ---- permutations ----
        trial_key = d[['subject', 'epoch_uid', 'condition']].drop_duplicates()
        rng = np.random.default_rng(42)
        pooled, maxima = [], []
        for i in range(n_perm):
            perm = trial_key.copy()
            perm['condition'] = (perm.groupby('subject')['condition']
                                 .transform(lambda x: rng.permutation(x.values)))
            dp = d.drop(columns='condition').merge(
                perm[['epoch_uid', 'condition']], on='epoch_uid', how='left')
            tp = timecourse(dp, times, ref, args.n_jobs)
            cl = cluster_sizes_1d(tp)
            sizes = [c[0] for c in cl]
            pooled.extend(sizes)
            maxima.append(max(sizes) if sizes else 0)
            if (i + 1) % 10 == 0:
                print(f'    ...{i+1}/{n_perm} permutations', flush=True)

        pooled = np.array(pooled)
        maxima = np.array(maxima)
        print(f'  null 95th pct  MAX {np.percentile(maxima, 95):.0f}   '
              f'POOLED {np.percentile(pooled, 95) if pooled.size else np.nan:.0f}')

        lines.append(name + f'   ({ca} vs {cb})')
        lines.append(f'  participants {len(both)}, trials {ca} '
                     f'{counts.loc[both, ca].sum()} / {cb} '
                     f'{counts.loc[both, cb].sum()}')
        lines.append(f'  null 95th percentile: MAX '
                     f'{np.percentile(maxima, 95):.0f}, POOLED '
                     f'{np.percentile(pooled, 95) if pooled.size else float("nan"):.0f}')

        if not obs_clusters:
            print('  no supra-threshold clusters in observed data')
            lines += ['  no supra-threshold clusters', '']
        for rank, (size, idx) in enumerate(obs_clusters[:5], start=1):
            t0, t1 = times[idx[0]], times[idx[-1]]
            p_max = (1 + (maxima >= size).sum()) / (1 + len(maxima))
            p_pool = ((1 + (pooled >= size).sum()) / (1 + len(pooled))
                      if pooled.size else np.nan)
            peak = t_obs[idx][np.nanargmax(np.abs(t_obs[idx]))]
            msg = (f'  cluster {rank}: {t0:+.3f} to {t1:+.3f} s, '
                   f'{size} samples, peak t = {peak:+.2f}  ->  '
                   f'p_MAX = {p_max:.4f}, p_POOLED = {p_pool:.4f}')
            print(msg)
            lines.append(msg)
            rows.append({'contrast': name, 'rank': rank, 'time_lo': t0,
                         'time_hi': t1, 'size': size, 'peak_t': peak,
                         'p_max': p_max, 'p_pooled': p_pool,
                         'n_subjects': len(both), 'n_perm': n_perm})
        lines.append('')

        pd.DataFrame({'time': times, 'tstat': t_obs}).to_csv(
            _out(f'tstats_{name}.csv'), index=False)

        plt.figure(figsize=(7, 3.2))
        plt.plot(times, t_obs, color='k', lw=1.4)
        plt.axhline(T_THRESHOLD, color='0.7', ls=':', lw=0.8)
        plt.axhline(-T_THRESHOLD, color='0.7', ls=':', lw=0.8)
        for size, idx in obs_clusters:
            p_max = (1 + (maxima >= size).sum()) / (1 + len(maxima))
            if p_max < 0.05:
                plt.axvspan(times[idx[0]], times[idx[-1]],
                            color='#c1272d', alpha=0.18, lw=0)
        plt.axvline(0, color='k', ls='--', lw=0.8)
        plt.xlabel('Time from feedback (s)')
        plt.ylabel('LMER t')
        plt.title(f'{name}  (n = {len(both)})', fontsize=10)
        plt.tight_layout()
        plt.savefig(_out(f'tcourse_{name}.png'), dpi=300)
        plt.close()

    if rows:
        pd.DataFrame(rows).to_csv(_out('cluster_results.csv'), index=False)

    lines += ['NOTE', '-' * 66,
              'p_MAX uses the largest cluster per permutation (standard FWER',
              'control). p_POOLED pools every cluster from every permutation,',
              'matching the procedure coded in wof_striatum_tfr.py, and is',
              'reported only so these numbers can be compared with the',
              'published ones. p_MAX is the defensible value.']

    with open(_out('summary.txt'), 'w') as f:
        f.write('\n'.join(lines))
    print('\n' + '\n'.join(lines[-8:]))
    print(f'\nWritten to {outdir}')


if __name__ == '__main__':
    main()
