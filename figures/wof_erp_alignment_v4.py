#!/usr/bin/env python
"""
Outcome-locked ERP for R3.1a  (v4 — behavioural labels)
=======================================================
Addresses Reviewer 3, comment 1a: "how can outcome responses start 200 ms
before the outcome is revealed?"

The evoked chain applies NO bandpass filter and NO smoothing — only the 60 Hz
notch from preprocessing — so it carries essentially no acausal leakage and can
test trigger alignment directly. Within a risk level, win and loss responses
should be indistinguishable before outcome onset and diverge after it.

v4 CHANGE — CONDITION LABELS FROM THE BEHAVIOURAL RECORD
--------------------------------------------------------
v3 used the epoch annotations written by wof_process_eeg.py. Those take the
RISK label from the behavioural file but the WIN/LOSE label from the trigger
stream, and the two disagree for P03 (54% of outcome labels) and
P09 (66%). 80 of 1225 outcome trials are affected, concentrated in the
small conditions: 24 of 54 high-risk wins are actually losses.

The behavioural log is authoritative over the port codes,
so conditions are now derived as risk + '_' + win/lose from the trial table,
with the triggers used only for timing. Every number and the figure must be
regenerated; the v3 values quoted in the response letter are superseded.

Baseline is -1.0 to -0.5 s, deliberately DISJOINT from the -0.5 to 0 s
pre-onset test window: baseline correction forces the mean over the baseline
window to zero, so testing inside it would be circular.

READ/WRITE POLICY
-----------------
Reads the source data tree; writes ONLY under ${WOF_WORK}/.

Runs in the `seeg` environment (no R needed), or the shared lab environment on c02.

Adrian Aleman, September 2026
"""

import os
import re
import glob
import sys
import argparse
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from scipy.stats import wilcoxon
import mne

# ---------------------------------------------------------------------------

STRIATUM_METADATA = '${WOF_SOURCE}/seeg/metadata/seeg_striatum_electrodes.csv'
PROCESSED_DIR = '${WOF_SOURCE}/wof/analysis/subject_specific'
TRIAL_TABLE = ('${WOF_WORK}/wof_revision/derivatives/trial_table/'
               'trial_table.csv')
OUTDIR = '${WOF_WORK}/wof_revision/derivatives/erp_alignment_v4'

TARGET_SFREQ = 256
EPOCH_TMIN, EPOCH_TMAX = -4.0, 2.0
BASELINE = (-1.0, -0.5)
PRE_WINDOW = (-0.5, 0.0)          # disjoint from BASELINE
POST_WINDOW = (0.0, 0.5)
PLOT_TMIN, PLOT_TMAX = -1.0, 1.5
AMP_SD_MULTIPLE = 5.0     # exclude channels above this x the median sd

RISK_LEVELS = [('Low', 'low_win', 'low_lose'), ('High', 'high_win', 'high_lose')]
CONDITIONS = ['low_win', 'low_lose', 'high_win', 'high_lose']
COLORS = {'low_lose': '#c1272d', 'low_win': '#0b7fab',
          'high_lose': '#7b4ea3', 'high_win': '#5aa9d6'}
LABELS = {'low_win': 'Win', 'low_lose': 'Loss',
          'high_win': 'Win', 'high_lose': 'Loss'}

matplotlib.rcParams['pdf.fonttype'] = 42
matplotlib.rcParams['font.size'] = 9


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


# ---------------------------------------------------------------------------

def get_contact(raw, contact, subj):
    """Pick `contact`, reconstructing a spanning bipolar derivation if needed.

    Some VS contacts in the metadata span two electrode steps (e.g.
    P12's LVS1-LVS3), which is not a recorded channel: it is the sum of
    the two adjacent pairs, since the middle contact cancels. Returns None if
    the contact cannot be formed, and the caller reports the skip rather than
    dropping the participant silently.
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


def extract_subject(subj, contact):
    """Epoch the unfiltered signal and attach trial numbers."""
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

        events, event_id = mne.events_from_annotations(raw, verbose='ERROR')
        inv = {v: k for k, v in event_id.items()}
        conds = np.array([inv[c] for c in events[:, 2]])
        fams = np.array(['outcome' if (c.endswith('_win') or
                                       c.endswith('_lose'))
                         else 'other' for c in conds])
        trial_of_event = np.full(len(events), -1, dtype=int)
        idx = np.where(fams == 'outcome')[0]
        trial_of_event[idx] = np.arange(1, len(idx) + 1)

        epochs = mne.Epochs(raw, events, event_id, tmin=EPOCH_TMIN,
                            tmax=EPOCH_TMAX, baseline=BASELINE, preload=True,
                            verbose='ERROR')
        kept = epochs.selection
        df = epochs.to_data_frame(scalings={'eeg': 1, 'seeg': 1})
        df.rename(columns={contact: 'amplitude'}, inplace=True)
        mapping = pd.DataFrame({'epoch': np.sort(df['epoch'].unique()),
                                'trial': trial_of_event[kept],
                                'family': fams[kept]})
        df = df.merge(mapping, on='epoch', how='left')
        df['subject'] = subj
        df['session'] = sess
        frames.append(df[['subject', 'session', 'trial', 'family', 'epoch',
                          'time', 'amplitude']])

    return pd.concat(frames, ignore_index=True) if frames else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--skip-extraction', action='store_true')
    args = ap.parse_args()

    outdir = _assert_safe_outdir()
    print(f'Reading : {PROCESSED_DIR}  (read-only)')
    print(f'Writing : {outdir}')
    print(f'Labels  : behavioural record (triggers used only for timing)')
    print(f'Baseline {BASELINE}, pre-window {PRE_WINDOW}, '
          f'post-window {POST_WINDOW}\n')

    cache = _out('erp_epochs.csv')
    if args.skip_extraction and os.path.exists(cache):
        d = pd.read_csv(cache)
        print('Loaded cached epochs')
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
            r = extract_subject(subj, contact)
            if r is not None:
                frames.append(r)
                print(f'  {subj}: {r["epoch"].nunique()} epochs')
        if not frames:
            sys.exit('No data extracted.')
        d = pd.concat(frames, ignore_index=True)
        d.to_csv(cache, index=False)

    tt = pd.read_csv(TRIAL_TABLE)[['subject', 'session', 'trial',
                                   'risk', 'win_lose']]
    d = d[d['family'] == 'outcome'].merge(
        tt, on=['subject', 'session', 'trial'], how='inner')
    d['condition'] = (d['risk'] + '_' +
                      d['win_lose'].replace({'loss': 'lose'}))
    d['time'] = d['time'].round(6)
    d['amplitude_uv'] = d['amplitude'] * 1e6

    # AMPLITUDE EXCLUSION. Unlike the envelope analyses, this figure is in raw
    # microvolts, so a participant whose channel sits an order of magnitude
    # above the rest dominates the group mean and the SEM shading. Exclude on a
    # stated criterion rather than by eye, and report it.
    amp = d.groupby('subject')['amplitude_uv'].std()
    thresh = AMP_SD_MULTIPLE * amp.median()
    loud = amp[amp > thresh]
    print(f'\nAmplitude screen: median sd {amp.median():.1f} uV, '
          f'threshold {thresh:.1f} uV ({AMP_SD_MULTIPLE}x median)')
    if len(loud):
        for subj, v in loud.sort_values(ascending=False).items():
            print(f'  EXCLUDED {subj}: sd {v:.1f} uV '
                  f'({v/amp.median():.1f}x median)')
        d = d[~d['subject'].isin(loud.index)]
    else:
        print('  no participant exceeds the threshold')

    # GUARD: risk comes from the behavioural file in both pipelines, so a
    # risk-label disagreement means the trial numbering is misaligned.
    one = d.drop_duplicates(['subject', 'session', 'trial'])
    risk_trig = one['condition'].str.rsplit('_', n=1).str[0]
    risk_bad = one.loc[risk_trig.values != one['risk'].values, 'subject']
    if len(risk_bad):
        for subj, n in risk_bad.value_counts().items():
            print(f'  ⚠ {subj}: {n} trials where the RISK label disagrees '
                  f'- DROPPED (misalignment)')
        d = d[~d['subject'].isin(risk_bad.unique())]
    else:
        print('  risk labels agree for every participant')

    counts = (d.drop_duplicates(['subject', 'session', 'trial'])
              .groupby('condition').size())
    print('\nTrial counts (behavioural labels):')
    print(counts.to_string())

    lines = ['Outcome-locked ERP - R3.1a  (behavioural labels)', '=' * 58, '',
             'No bandpass filtering or smoothing; 60 Hz notch only.',
             f'Baseline {BASELINE[0]} to {BASELINE[1]} s, disjoint from the',
             f'pre-onset test window {PRE_WINDOW[0]} to {PRE_WINDOW[1]} s.',
             'Condition labels from the behavioural record.',
             f'Participants whose channel sd exceeds {AMP_SD_MULTIPLE}x the '
             f'median are excluded (this figure is in raw uV).', '',
             'Trial counts:', counts.to_string(), '']

    plot = d[(d['time'] >= PLOT_TMIN) & (d['time'] <= PLOT_TMAX)]
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.3))
    rows = []

    for ax, panel, (risk, win_c, lose_c) in zip(axes, 'AB', RISK_LEVELS):
        for cond in (win_c, lose_c):
            sub = plot[plot['condition'] == cond]
            if sub.empty:
                continue
            m = sub.groupby(['subject', 'time'])['amplitude_uv'].mean()
            m = m.groupby('time').agg(['mean', 'sem'])
            n_tr = int(counts.get(cond, 0))
            n_su = sub['subject'].nunique()
            ax.plot(m.index, m['mean'], color=COLORS[cond], lw=1.4,
                    label=f'{LABELS[cond]} ({n_tr} trials, {n_su} part.)')
            ax.fill_between(m.index, m['mean'] - m['sem'],
                            m['mean'] + m['sem'], color=COLORS[cond],
                            alpha=0.20, lw=0)
        ax.axvspan(*BASELINE, color='0.5', alpha=0.16, lw=0)
        ax.axvspan(*PRE_WINDOW, color='steelblue', alpha=0.08, lw=0)
        ax.axvline(0, color='k', ls='--', lw=0.8)
        ax.axhline(0, color='0.6', lw=0.6)
        ax.set_xlim(PLOT_TMIN, PLOT_TMAX)
        ax.set_xlabel('Time from outcome onset (s)')
        ax.set_ylabel('Amplitude (µV)')
        ax.set_title(f'{risk}-risk trials', fontsize=9.5)
        ax.text(-0.16, 1.06, panel, transform=ax.transAxes, fontsize=12,
                fontweight='bold', va='top')
        ax.legend(frameon=False, fontsize=7, loc='upper left')
        for s_ in ('top', 'right'):
            ax.spines[s_].set_visible(False)

        # ---- statistics ----
        lines.append(f'{risk}-risk, win minus loss:')
        for label, win in [('pre ', PRE_WINDOW), ('post', POST_WINDOW)]:
            per = {}
            for cond in (win_c, lose_c):
                s = d[(d['condition'] == cond) & (d['time'] >= win[0]) &
                      (d['time'] < win[1])]
                per[cond] = s.groupby('subject')['amplitude_uv'].mean()
            common = per[win_c].index.intersection(per[lose_c].index)
            if len(common) < 3:
                lines.append(f'  {label} [{win[0]}, {win[1]}]: only '
                             f'{len(common)} paired participants, skipped')
                continue
            diff = per[win_c][common] - per[lose_c][common]
            try:
                stat, p = wilcoxon(diff)
            except Exception:
                stat, p = np.nan, np.nan
            msg = (f'  {label} [{win[0]}, {win[1]}]: '
                   f'{diff.mean():+.2f} ± {diff.std(ddof=1):.2f} µV, '
                   f'n = {len(common)}, W = {stat:.0f}, p = {p:.3f}')
            print(msg)
            lines.append(msg)
            rows.append({'risk': risk, 'window': label.strip(),
                         'tmin': win[0], 'tmax': win[1],
                         'mean_diff_uv': diff.mean(),
                         'sd_uv': diff.std(ddof=1), 'n': len(common),
                         'W': stat, 'p': p})
        lines.append('')

    fig.tight_layout()
    fig.savefig(_out('FigS5_R3.1a_outcome_locked_erp.png'), dpi=600,
                bbox_inches='tight')
    fig.savefig(_out('FigS5_R3.1a_outcome_locked_erp.pdf'),
                bbox_inches='tight')
    pd.DataFrame(rows).to_csv(_out('erp_statistics.csv'), index=False)

    lines += ['NOTE', '-' * 58,
              'These values SUPERSEDE the v3 numbers quoted in the response',
              'letter, which were computed with the trigger labels. The',
              'argument is unchanged; the numbers and the figure are not.']

    with open(_out('summary.txt'), 'w') as f:
        f.write('\n'.join(lines))
    print('\n' + '\n'.join(lines[-6:]))
    print(f'\nWritten to {outdir}')


if __name__ == '__main__':
    main()
