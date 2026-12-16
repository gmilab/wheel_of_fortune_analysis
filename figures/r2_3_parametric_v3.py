#!/usr/bin/env python
"""
R2.3 — parametric prediction-error analyses  (v3)
=================================================
v3 ADDS THE WITHIN-LOSSES CONTROL
---------------------------------
`reward_foregone` is 0 on every WIN trial and positive on every LOSS trial, so
a significant effect of it is confounded with outcome valence: it could mean
"the VS responds to losses" rather than "the VS tracks what was missed".

The decisive test restricts to LOSS TRIALS ONLY and asks whether the MAGNITUDE
of the foregone reward still predicts the signal. Within losses every trial is
a loss, so valence is held constant and only the counterfactual magnitude
varies.

  loss_foregone   envelope ~ reward_foregone + (1|subject),  loss trials only
  loss_foregone_ev  adds chosen_ev as a covariate, so the effect cannot be
                    explained by the chosen option's value
  win_foregone_ctrl the same model on WIN trials, where reward_foregone is
                    identically zero - a negative control that MUST come out
                    null; if it does not, something is wrong.

v2 CHANGE: condition/outcome information now comes from the BEHAVIOURAL record
rather than the trigger stream. The epoch annotations written by
wof_process_eeg.py take the risk label from behaviour but win/lose from the
triggers, and those disagree for P03 (54% of outcome labels) and
P09 (66%); 80 of 1225 outcome trials are affected. The regressors used
here (reward_received, chosen_ev, rpe_*, reward_foregone) are all derived from
the behavioural record in the trial table, so they were already unaffected -
but the participant-dropping validation in v1 removed P03 and P09 entirely
on the basis of the trigger labels. In v2 the validation no longer drops
participants; it reports the disagreement and proceeds, because the behavioural
record is taken as authoritative and the triggers are used only for timing.

Reviewer 2, comment 3 asks us to move beyond categorical contrasts:

  "why not compute the actual prediction error experienced on every trial and
   examine whether VS signal scales with the prediction error? ... the most
   stringent test would be to show that at the time of lottery presentation
   (or anticipation), VS signal can be predicted by expected value of the
   chosen option (positive effect); AND at the time of outcome, VS signal can
   be predicted by the reward amount (>0 effect), and with the expected value
   (<0 effect). The same logic can be applied to looking for a counterfactual
   prediction error signal."

Models fitted (each at every timepoint, trial-level, cluster-corrected):

  SELECTION-LOCKED
    sel_ev        envelope ~ chosen_ev + (1|subject)
                  R2's first prediction: positive effect of expected value.

  OUTCOME-LOCKED
    out_rew_ev    envelope ~ reward_received + chosen_ev + (1|subject)
                  R2's stringent test: reward positive, EV negative. Together
                  these two terms ARE a conventional prediction error, but
                  entered separately so the signs can be inspected.
    out_rpe_conv  envelope ~ rpe_conventional + (1|subject)
    out_rpe_cf    envelope ~ rpe_counterfactual + (1|subject)
    out_foregone  envelope ~ reward_foregone + (1|subject)
                  The counterfactual-specific quantity: what the unchosen
                  option would have paid.

NOTE ON R2.10
-------------
Conventional and counterfactual RPE correlate at r = 0.95 in this design,
because a single wheel spin determines both the obtained and the foregone
reward. They therefore cannot be entered in the same model, and are fitted
separately here. `out_foregone` is the closest available test of a specifically
counterfactual influence.

TRIAL MAPPING
-------------
MNE epoch indices count ALL annotated events (selection, spinner, win, lose),
so they are not trial numbers. Trials are recovered by taking events of the
relevant type in order — every trial contributes exactly one outcome event and
one selection event — and indexing through epochs.selection so that dropped
epochs are handled correctly. Counts are checked against the behavioural file
and any mismatch is reported.

READ/WRITE POLICY
-----------------
Reads the source data tree; writes ONLY under ${WOF_WORK}/.

Run in the shared lab environment:
  ${WOF_PYTHON}/miniconda3/envs/seeg_analysis/bin/python r2_3_parametric.py --quick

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
TRIAL_TABLE = ('${WOF_WORK}/wof_revision/derivatives/trial_table/'
               'trial_table.csv')
OUTDIR = '${WOF_WORK}/wof_revision/derivatives/r2_3_parametric_v3'
# The extracted envelopes are identical whichever trial subset is analysed, so
# the cache always lives in the base directory and is shared between runs.
CACHE_DIR = OUTDIR

TARGET_SFREQ = 256
L_FREQ, H_FREQ = 1, 4
EPOCH_TMIN, EPOCH_TMAX = -4.0, 4.0
ANALYSIS_TMIN, ANALYSIS_TMAX = -0.5, 1.0
DECIM = 4
T_THRESHOLD = 2.0
N_PERMUTATIONS = 1000
N_JOBS = 16

# (name, event family, formula, term whose t-statistic we track)
MODELS = [
    ('sel_ev',       'selection', 'envelope ~ chosen_ev + (1|subject)',
     'chosen_ev'),
    ('out_rew_ev',   'outcome',
     'envelope ~ reward_received + chosen_ev + (1|subject)',
     'reward_received'),
    ('out_rew_ev_EV', 'outcome',
     'envelope ~ reward_received + chosen_ev + (1|subject)',
     'chosen_ev'),
    ('out_rpe_conv', 'outcome', 'envelope ~ rpe_conventional + (1|subject)',
     'rpe_conventional'),
    ('out_rpe_cf',   'outcome', 'envelope ~ rpe_counterfactual + (1|subject)',
     'rpe_counterfactual'),
    ('out_foregone', 'outcome', 'envelope ~ reward_foregone + (1|subject)',
     'reward_foregone'),
    # --- within-losses control (v3) ---
    ('loss_foregone', 'outcome', 'envelope ~ reward_foregone + (1|subject)',
     'reward_foregone'),
    ('loss_foregone_ev', 'outcome',
     'envelope ~ reward_foregone + chosen_ev + (1|subject)',
     'reward_foregone'),
    ('win_foregone_ctrl', 'outcome',
     'envelope ~ reward_foregone + (1|subject)', 'reward_foregone'),
]

# Restrict certain models to a subset of trials. Holding valence constant is
# what separates a counterfactual effect from a loss effect.
MODEL_SUBSET = {
    'loss_foregone': ('won', 0),
    'loss_foregone_ev': ('won', 0),
    'win_foregone_ctrl': ('won', 1),
}

# Regressors that must be shuffled together when permuting a given model
MODEL_REGRESSORS = {
    'sel_ev': ['chosen_ev'],
    'out_rew_ev': ['reward_received', 'chosen_ev'],
    'out_rew_ev_EV': ['reward_received', 'chosen_ev'],
    'out_rpe_conv': ['rpe_conventional'],
    'out_rpe_cf': ['rpe_counterfactual'],
    'out_foregone': ['reward_foregone'],
    'loss_foregone': ['reward_foregone'],
    'loss_foregone_ev': ['reward_foregone', 'chosen_ev'],
    'win_foregone_ctrl': ['reward_foregone'],
}


def _assert_safe_outdir():
    real = os.path.realpath(OUTDIR)
    if not real.startswith('${WOF_WORK}/'):
        sys.exit(f'REFUSING TO RUN: {real} is outside ${WOF_WORK}/')
    os.makedirs(real, exist_ok=True)
    return real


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


def _out(name):
    path = os.path.realpath(os.path.join(OUTDIR, name))
    if not path.startswith(os.path.realpath(OUTDIR)):
        raise RuntimeError(f'Refusing to write outside OUTDIR: {path}')
    return path


# ---------------------------------------------------------------------------
# Extraction with trial mapping
# ---------------------------------------------------------------------------

def event_family(cond):
    if cond.endswith('_win') or cond.endswith('_lose'):
        return 'outcome'
    if cond.endswith('_selection'):
        return 'selection'
    if cond.endswith('_spinner'):
        return 'spinner'
    return 'other'


def extract_subject(subj, contact, beh_counts):
    subj_dir = os.path.join(PROCESSED_DIR, subj)
    if not os.path.isdir(subj_dir):
        return None, []

    frames, notes = [], []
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
        fams = np.array([event_family(c) for c in conds])

        # trial number = running count within each event family, in time order
        trial_of_event = np.full(len(events), -1, dtype=int)
        for fam in ('outcome', 'selection'):
            idx = np.where(fams == fam)[0]
            trial_of_event[idx] = np.arange(1, len(idx) + 1)
            n_beh = beh_counts.get((subj, sess), None)
            if n_beh is not None and len(idx) != n_beh:
                notes.append(f'{subj} {sess}: {len(idx)} {fam} events vs '
                             f'{n_beh} behavioural trials')

        epochs = mne.Epochs(env, events, event_id, tmin=EPOCH_TMIN,
                            tmax=EPOCH_TMAX, baseline=None, preload=True,
                            verbose='ERROR')
        kept = epochs.selection                     # indices into `events`
        df = epochs.to_data_frame(scalings={'eeg': 1, 'seeg': 1})
        df.rename(columns={contact: 'envelope'}, inplace=True)

        epoch_ids = np.sort(df['epoch'].unique())
        mapping = pd.DataFrame({
            'epoch': epoch_ids,
            'trial': trial_of_event[kept],
            'family': fams[kept],
        })
        df = df.merge(mapping, on='epoch', how='left')
        df['subject'] = subj
        df['session'] = sess
        frames.append(df[['subject', 'session', 'trial', 'family', 'epoch',
                          'condition', 'time', 'envelope']])

    return (pd.concat(frames, ignore_index=True) if frames else None), notes


# ---------------------------------------------------------------------------

def fit_timepoint(tdf, formula, term):
    try:
        with contextlib.redirect_stdout(io.StringIO()), \
             contextlib.redirect_stderr(io.StringIO()):
            m = Lmer(formula, data=tdf)
            m.fit(summarize=False)
            s = m.summary()
        if term not in s.index:
            return np.nan, np.nan
        return float(s.loc[term, 'T-stat']), float(s.loc[term, 'Estimate'])
    except Exception:
        return np.nan, np.nan


def timecourse(df, times, formula, term, n_jobs):
    parts = {t: g for t, g in df.groupby('time')}
    res = Parallel(n_jobs=n_jobs, backend='loky')(
        delayed(fit_timepoint)(parts[t], formula, term) for t in times)
    return np.array([r[0] for r in res]), np.array([r[1] for r in res])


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
    ap.add_argument('--quick', action='store_true')
    ap.add_argument('--skip-extraction', action='store_true')
    ap.add_argument('--models', default=None,
                    help='comma-separated subset of model names')
    ap.add_argument('--n-jobs', type=int, default=N_JOBS)
    ap.add_argument('--exclude-neutral', action='store_true',
                    help='keep only low/high risk outcomes, dropping balanced '
                         '(neutral) trials, to match the condition filter used '
                         'in the parallel analysis')
    args = ap.parse_args()

    n_perm = 20 if args.quick else N_PERMUTATIONS
    global OUTDIR
    if args.exclude_neutral:
        OUTDIR = OUTDIR + '_noneutral'
    outdir = _assert_safe_outdir()
    print(f'Reading : {PROCESSED_DIR}  (read-only)')
    print(f'          {TRIAL_TABLE}')
    print(f'Writing : {outdir}')
    print(f'Band {L_FREQ}-{H_FREQ} Hz | window {ANALYSIS_TMIN} to '
          f'{ANALYSIS_TMAX} s | decim {DECIM} | {n_perm} permutations\n')

    if not os.path.exists(TRIAL_TABLE):
        sys.exit(f'Trial table not found: {TRIAL_TABLE}\n'
                 'Run build_trial_table.py first.')
    tt = pd.read_csv(TRIAL_TABLE)
    beh_counts = tt.groupby(['subject', 'session']).size().to_dict()

    os.makedirs(CACHE_DIR, exist_ok=True)
    cache = os.path.join(CACHE_DIR, 'envelopes_with_trials.csv')
    if args.skip_extraction and os.path.exists(cache):
        env = pd.read_csv(cache)
        print('Loaded cached envelopes')
    else:
        meta = pd.read_csv(STRIATUM_METADATA)
        frames, all_notes = [], []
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
            d, notes = extract_subject(subj, contact, beh_counts)
            all_notes.extend(notes)
            if d is not None:
                frames.append(d)
                print(f'  {subj}: {d["epoch"].nunique()} epochs')
        if not frames:
            sys.exit('No data extracted.')
        env = pd.concat(frames, ignore_index=True)
        env.to_csv(cache, index=False)
        if all_notes:
            print('\nTRIAL-COUNT MISMATCHES:')
            for n in all_notes:
                print('  ' + n)

    env['time'] = env['time'].round(6)
    env = env[(env['time'] >= ANALYSIS_TMIN) & (env['time'] <= ANALYSIS_TMAX)]
    times = np.sort(env['time'].unique())[::DECIM]
    env = env[env['time'].isin(times)]

    merged = env.merge(tt, on=['subject', 'session', 'trial'], how='inner')
    print(f'\nmerged: {len(merged)} rows, '
          f'{merged["subject"].nunique()} participants')

    # Unmatched rows broken down by event family. Spinner events carry no
    # trial number by design and are expected to be dropped (~1/3 of epochs).
    lost = env.merge(tt[['subject', 'session', 'trial']],
                     on=['subject', 'session', 'trial'], how='left',
                     indicator=True)
    lost = lost[lost['_merge'] == 'left_only']
    if len(lost):
        print('unmatched rows by event family '
              '(spinner is expected, it has no trial number):')
        for fam, n in lost['family'].value_counts().items():
            print(f'    {fam:10s} {n:8d} ({100*n/len(env):.1f}%)')

    # ---- Report trigger-vs-behaviour disagreement (no longer drops) ----
    # v1 dropped participants whose epoch labels disagreed with the trial
    # table. That was the wrong response: the disagreement is in the TRIGGER
    # labels, while every regressor used here comes from the behavioural
    # record. So we report it and proceed on the behavioural labels.
    print('\nTRIGGER vs BEHAVIOUR (reported, not used to exclude):')
    for fam in ('outcome', 'selection'):
        sub = merged[merged['family'] == fam]
        if sub.empty:
            continue
        one = sub.drop_duplicates(['subject', 'session', 'trial'])
        if fam == 'outcome':
            expect = one['risk'] + '_' + np.where(one['won'] == 1, 'win',
                                                  'lose')
        else:
            expect = one['risk'] + '_selection'
        agree = (one['condition'].values == expect.values)
        print(f'  {fam:10s} {agree.mean()*100:5.1f}% agreement '
              f'({agree.sum()}/{len(agree)} trials)')
        # Risk comes from the behavioural file in BOTH pipelines, so a risk
        # disagreement means misalignment, not a relabelling. Drop those.
        risk_trig = one['condition'].str.rsplit('_', n=1).str[0]
        risk_bad = one.loc[risk_trig.values != one['risk'].values, 'subject']
        for subj, g in one.assign(_ok=agree).groupby('subject'):
            if g['_ok'].mean() < 0.99:
                print(f'      {subj}: {g["_ok"].mean()*100:.1f}% '
                      f'({int((~g["_ok"]).sum())} trials) - trigger labels '
                      f'disagree; behavioural values used')
        if len(risk_bad):
            for subj, n in risk_bad.value_counts().items():
                print(f'      ⚠ {subj}: {n} trials where the RISK label '
                      f'disagrees - DROPPED (misalignment)')
            merged = merged[~merged['subject'].isin(risk_bad.unique())]
    # Condition column replaced by the behavioural label so any downstream use
    # is consistent with the regressors.
    merged['condition_trigger'] = merged['condition']
    is_out = merged['family'] == 'outcome'
    merged.loc[is_out, 'condition'] = (
        merged.loc[is_out, 'risk'] + '_' +
        np.where(merged.loc[is_out, 'won'] == 1, 'win', 'lose'))

    if args.exclude_neutral:
        keep = ['low_lose', 'low_win', 'high_lose', 'high_win']
        before = merged[merged['family'] == 'outcome'] \
            .drop_duplicates(['subject', 'session', 'trial']).shape[0]
        merged = merged[(merged['family'] != 'outcome') |
                        (merged['condition'].isin(keep))]
        after = merged[merged['family'] == 'outcome'] \
            .drop_duplicates(['subject', 'session', 'trial']).shape[0]
        print(f'\nExcluding neutral outcomes: {before} -> {after} '
              f'outcome trials\n')

    selected = ([m for m in MODELS if m[0] in args.models.split(',')]
                if args.models else MODELS)

    lines = ['R2.3 - parametric prediction-error analyses', '=' * 60, '',
             'Trial-level LMER fitted at each timepoint, cluster-corrected',
             f'across time (|t| >= {T_THRESHOLD}, {n_perm} permutations,',
             'regressors shuffled across trials within participant,',
             'max-cluster null).',
             f'Band {L_FREQ}-{H_FREQ} Hz, window {ANALYSIS_TMIN} to '
             f'{ANALYSIS_TMAX} s, {len(times)} timepoints', '']
    rows = []

    for name, fam, formula, term in selected:
        print('=' * 60)
        print(f'{name}   [{fam}-locked]   {formula}   term: {term}')
        print('=' * 60)
        d = merged[merged['family'] == fam].copy()
        if name in MODEL_SUBSET:
            col, val = MODEL_SUBSET[name]
            d = d[d[col] == val]
            print(f'  restricted to {col} == {val}: '
                  f'{d.drop_duplicates(["subject","session","trial"]).shape[0]} '
                  f'trials')
        need = MODEL_REGRESSORS[name] + ['envelope', 'subject', 'trial']
        d = d.dropna(subset=[c for c in need if c in d.columns])
        if d.empty:
            print('  no data'); lines += [f'{name}: no data', '']; continue
        n_trials = d.groupby('subject')['trial'].nunique()
        print(f'  {len(n_trials)} participants, {n_trials.sum()} trials')
        const = [r for r in MODEL_REGRESSORS[name] if d[r].nunique() <= 1]
        if const:
            print(f'  SKIPPED: {const} constant in this subset '
                  f'(no variance to model)')
            lines += [f'{name}: skipped, {const} constant in this subset', '']
            continue

        t_obs, beta = timecourse(d, times, formula, term, args.n_jobs)
        nan_frac = float(np.isnan(t_obs).mean())
        if nan_frac:
            print(f'  WARNING: {nan_frac:.1%} of timepoints failed to fit')

        obs = sorted(cluster_sizes_1d(t_obs), key=lambda x: -x[0])

        regs = MODEL_REGRESSORS[name]
        trial_key = d[['subject', 'trial'] + regs].drop_duplicates()
        rng = np.random.default_rng(42)
        maxima = []
        for i in range(n_perm):
            # Shuffle regressor ROWS together within participant. A
            # column-wise transform would permute each regressor
            # independently and destroy their joint structure.
            pieces = []
            for _, g in trial_key.groupby('subject', sort=False):
                gg = g.copy()
                gg[regs] = g[regs].to_numpy()[rng.permutation(len(g))]
                pieces.append(gg)
            perm = pd.concat(pieces, ignore_index=True)
            dp = d.drop(columns=regs).merge(
                perm, on=['subject', 'trial'], how='left')
            tp, _ = timecourse(dp, times, formula, term, args.n_jobs)
            cl = cluster_sizes_1d(tp)
            maxima.append(max([c[0] for c in cl]) if cl else 0)
            if (i + 1) % 10 == 0:
                print(f'    ...{i+1}/{n_perm}', flush=True)
        maxima = np.array(maxima)

        lines.append(f'{name}  [{fam}-locked]')
        lines.append(f'  {formula}   (term: {term})')
        lines.append(f'  {len(n_trials)} participants, {n_trials.sum()} trials'
                     + (f', {nan_frac:.1%} fits failed' if nan_frac else ''))
        lines.append(f'  null 95th percentile: {np.percentile(maxima, 95):.0f}')
        if not obs:
            print('  no supra-threshold clusters')
            lines.append('  no supra-threshold clusters')
        for rank, (size, idx) in enumerate(obs[:3], start=1):
            t0, t1 = times[idx[0]], times[idx[-1]]
            p = (1 + (maxima >= size).sum()) / (1 + len(maxima))
            k = int(np.nanargmax(np.abs(t_obs[idx])))
            msg = (f'  cluster {rank}: {t0:+.3f} to {t1:+.3f} s, {size} '
                   f'samples, peak t = {t_obs[idx][k]:+.2f}, '
                   f'beta = {beta[idx][k]:+.4g}  ->  p = {p:.4f}')
            print(msg)
            lines.append(msg)
            rows.append({'model': name, 'family': fam, 'term': term,
                         'rank': rank, 'time_lo': t0, 'time_hi': t1,
                         'size': size, 'peak_t': t_obs[idx][k],
                         'beta': beta[idx][k], 'p': p,
                         'n_subjects': len(n_trials),
                         'n_trials': int(n_trials.sum()), 'n_perm': n_perm})
        lines.append('')

        pd.DataFrame({'time': times, 'tstat': t_obs, 'beta': beta}).to_csv(
            _out(f'tstats_{name}.csv'), index=False)

        plt.figure(figsize=(7, 3))
        plt.plot(times, t_obs, color='k', lw=1.4)
        plt.axhline(T_THRESHOLD, color='0.7', ls=':', lw=0.8)
        plt.axhline(-T_THRESHOLD, color='0.7', ls=':', lw=0.8)
        for size, idx in obs:
            if (1 + (maxima >= size).sum()) / (1 + len(maxima)) < 0.05:
                plt.axvspan(times[idx[0]], times[idx[-1]],
                            color='#c1272d', alpha=0.18, lw=0)
        plt.axvline(0, color='k', ls='--', lw=0.8)
        plt.xlabel(f'Time from {fam} (s)')
        plt.ylabel(f't for {term}')
        plt.title(name, fontsize=10)
        plt.tight_layout()
        plt.savefig(_out(f'tcourse_{name}.png'), dpi=300)
        plt.close()

    if rows:
        pd.DataFrame(rows).to_csv(_out('parametric_results.csv'), index=False)

    lines += ['READING THIS', '-' * 60,
              "R2's stringent test is out_rew_ev: reward_received should be",
              'POSITIVE and chosen_ev NEGATIVE at outcome, which together',
              'constitute a conventional prediction error. sel_ev tests their',
              'first prediction, a positive effect of expected value at',
              'selection.',
              '',
              'out_foregone is the counterfactual-specific test: does the',
              'reward the UNCHOSEN option would have paid predict the VS',
              'signal? Conventional and counterfactual RPE correlate at',
              'r = 0.95 here, so they cannot compete in one model (R2.10);',
              'the foregone reward is the cleanest available separation.',
              '',
              'THE DECISIVE ROW is loss_foregone. out_foregone is confounded',
              'with valence because reward_foregone is zero on every win.',
              'Within losses only, valence is constant and just the missed',
              'magnitude varies: a surviving effect there is genuinely',
              'counterfactual; a null means the earlier effect was a loss',
              'response and the claim must be weakened accordingly.']

    with open(_out('summary.txt'), 'w') as f:
        f.write('\n'.join(lines))
    print('\n' + '\n'.join(lines[-12:]))
    print(f'\nWritten to {outdir}')


if __name__ == '__main__':
    main()
