#!/usr/bin/env python
"""
Is the beta-choice link independent of how beta was defined?
============================================================
Single-trial beta before choice predicts whether the risky option is taken
(OR 0.82, p = 0.020, controlling for the wheel's odds). But the band
(19-25 Hz) and the pre-choice window were chosen because they distinguished
high- from low-risk selections - the same variable being predicted. So part of
that result may be circular.

This removes the circularity with leave-one-participant-out selection:

  for each participant P
      using the OTHER 18 participants only, find the pre-choice time window
      where beta best separates high- from low-risk selections
      (largest |t| from a participant-level comparison, contiguous run)
      apply that window to P, and record P's trials
  then fit the choice model on the pooled held-out trials

Nothing about a participant's own data informs the window applied to them, so
a surviving effect is independent evidence rather than a restatement of
Figure 3. The band is left as the manuscript's 19-25 Hz, since the files are
already filtered; only the window is re-selected, which is the part with the
most freedom.

Reported alongside:
  - the naive (non-independent) result, for comparison
  - a permutation test shuffling choice within participant, so the
    leave-one-out procedure itself cannot manufacture an effect

  ${WOF_PYTHON}/miniconda3/envs/seeg_analysis/bin/python beta_choice_loso.py
"""

import contextlib
import glob
import io
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats
from pymer4.models import Lmer

BETA_DIR = ('${WOF_SOURCE}/wof/analysis/striatum_only_revisedSept2026/'
            'beta_band/subject_specific_epochs')
TRIAL_TABLE = ('${WOF_WORK}/wof_revision/derivatives/trial_table/'
               'trial_table.csv')
OUTDIR = '${WOF_WORK}/wof_revision/derivatives/beta_choice'
SEARCH = (-0.5, 0.0)      # pre-choice period the window is selected within
MIN_LEN = 0.05            # shortest acceptable window, seconds
N_PERM = 500

LINES = []


def say(s=''):
    print(s, flush=True)
    LINES.append(s)


def _out(name):
    real = os.path.realpath(OUTDIR)
    if not real.startswith('${WOF_WORK}/'):
        sys.exit('refusing to write outside Adrian\'s tree')
    os.makedirs(real, exist_ok=True)
    return os.path.join(real, name)


def fit(formula, data, term):
    try:
        with contextlib.redirect_stdout(io.StringIO()), \
             contextlib.redirect_stderr(io.StringIO()):
            m = Lmer(formula, data=data, family='binomial')
            m.fit(summarize=False)
            r = m.summary().loc[term]
        return float(r['OR']), float(r['OR_2.5_ci']), float(r['OR_97.5_ci']), \
            float(r['P-val'])
    except Exception as exc:
        say(f'    FAILED: {str(exc)[:80]}')
        return (np.nan,) * 4


def load():
    frames = []
    for f in sorted(glob.glob(os.path.join(
            BETA_DIR, '*_striatum_betaband_epochs.csv'))):
        df = pd.read_csv(f)
        df['trial'] = (df.epoch // 3 + 1).astype(int)
        df = df[df.condition.str.contains('spinner')]
        frames.append(df.rename(
            columns={'amplitude_envelope_normalized': 'beta'})[
                ['subject', 'session', 'trial', 'time', 'beta']])
    e = pd.concat(frames, ignore_index=True)
    tt = pd.read_csv(TRIAL_TABLE)
    tt = tt[tt.session == tt.groupby('subject').session.transform('min')]
    d = e.merge(tt[['subject', 'session', 'trial', 'chose_high_risk', 'risk',
                    'wheel']], on=['subject', 'session', 'trial'],
                how='inner')
    d = d[(d.risk != 'neutral') & (d.time >= SEARCH[0] - 0.001)
          & (d.time <= 0.301)]
    d['highly_imbalanced'] = d.wheel.str.startswith('unbal').astype(int)
    return d


def select_window(train):
    """Pre-choice window where beta best separates the two choices, using
    participant-level means so no single participant dominates."""
    s = train[(train.time >= SEARCH[0]) & (train.time <= SEARCH[1])]
    per = (s.groupby(['subject', 'chose_high_risk', 'time']).beta.mean()
           .reset_index())
    w = per.pivot_table(index=['subject', 'time'], columns='chose_high_risk',
                        values='beta').dropna().reset_index()
    if w.empty:
        return SEARCH
    t = (w.groupby('time')
         .apply(lambda g: stats.ttest_rel(g[1], g[0]).statistic
                if len(g) > 2 else np.nan))
    t = t.dropna()
    if t.empty:
        return SEARCH
    sig = np.abs(t.values) >= 1.0
    best, cur = (0, -1, -1), None
    for i, v in enumerate(sig):
        if v and cur is None:
            cur = i
        if (not v or i == len(sig) - 1) and cur is not None:
            j = i if v else i - 1
            mass = float(np.nansum(np.abs(t.values[cur:j + 1])))
            if mass > best[0]:
                best = (mass, cur, j)
            cur = None
    if best[1] < 0:
        return SEARCH
    lo, hi = t.index[best[1]], t.index[best[2]]
    if hi - lo < MIN_LEN:
        mid = (lo + hi) / 2
        lo, hi = mid - MIN_LEN / 2, mid + MIN_LEN / 2
    return float(lo), float(hi)


def held_out_trials(d, shuffle_rng=None):
    """One row per trial, beta averaged over a window chosen without that
    participant's data."""
    rows, wins = [], []
    dd = d
    if shuffle_rng is not None:
        dd = d.copy()
        lab = (d.drop_duplicates(['subject', 'session', 'trial'])
               [['subject', 'session', 'trial', 'chose_high_risk']].copy())
        lab['chose_high_risk'] = lab.groupby('subject').chose_high_risk.\
            transform(lambda s: shuffle_rng.permutation(s.values))
        dd = d.drop(columns='chose_high_risk').merge(
            lab, on=['subject', 'session', 'trial'])
    for s in dd.subject.unique():
        lo, hi = select_window(dd[dd.subject != s])
        wins.append((s, lo, hi))
        t = dd[(dd.subject == s) & (dd.time >= lo) & (dd.time <= hi)]
        tm = (t.groupby(['subject', 'session', 'trial', 'chose_high_risk',
                         'highly_imbalanced']).beta.mean()
              .reset_index(name='beta'))
        tm['beta_z'] = ((tm.beta - tm.beta.mean()) / tm.beta.std()
                        if tm.beta.std() else 0.0)
        rows.append(tm)
    return pd.concat(rows, ignore_index=True), wins


def main():
    d = load()
    say('Beta and choice: leave-one-participant-out window selection')
    say('=' * 70)
    say(f'{d.subject.nunique()} participants, '
        f'{d.drop_duplicates(["subject","session","trial"]).shape[0]} '
        f'imbalanced trials')

    # naive, for comparison: the manuscript's window, chosen on all the data
    n = d[(d.time >= -0.3) & (d.time < 0.0)]
    tm = (n.groupby(['subject', 'session', 'trial', 'chose_high_risk',
                     'highly_imbalanced']).beta.mean().reset_index(name='b'))
    tm['beta_z'] = (tm.b - tm.b.mean()) / tm.b.std()
    o, lo_, hi_, p = fit(
        'chose_high_risk ~ beta_z + highly_imbalanced + (1|subject)',
        tm, 'beta_z')
    say(f'\nNaive (-300 to 0 ms, window fixed in advance for everyone):')
    say(f'   OR = {o:.3f} [{lo_:.3f}, {hi_:.3f}], p = {p:.4f}')

    held, wins = held_out_trials(d)
    say('\nWindows chosen from the other 18 participants:')
    for s, lo, hi in wins:
        say(f'   {s.replace("SEEG-", ""):8s} {lo:+.3f} to {hi:+.3f} s')
    o2, lo2, hi2, p2 = fit(
        'chose_high_risk ~ beta_z + highly_imbalanced + (1|subject)',
        held, 'beta_z')
    say(f'\nLeave-one-out (each participant tested with a window chosen '
        f'without them):')
    say(f'   OR = {o2:.3f} [{lo2:.3f}, {hi2:.3f}], p = {p2:.4f}, '
        f'{len(held)} trials')

    say(f'\nPermutation test ({N_PERM} shuffles of choice within participant,')
    say('the whole leave-one-out procedure repeated each time):')
    rng = np.random.default_rng(0)
    null = []
    for k in range(N_PERM):
        h, _ = held_out_trials(d, shuffle_rng=rng)
        oo, _, _, _ = fit(
            'chose_high_risk ~ beta_z + highly_imbalanced + (1|subject)',
            h, 'beta_z')
        if not np.isnan(oo):
            null.append(np.log(oo))
        if (k + 1) % 50 == 0:
            say(f'   ...{k + 1}/{N_PERM}')
    null = np.array(null)
    obs = np.log(o2)
    pperm = (np.sum(np.abs(null) >= abs(obs)) + 1) / (len(null) + 1)
    say(f'   observed log-OR {obs:+.3f}; null sd {null.std():.3f}; '
        f'p = {pperm:.4f}')

    pd.DataFrame(wins, columns=['subject', 'tmin', 'tmax']).to_csv(
        _out('loso_windows.csv'), index=False)
    say('\nREADING THIS')
    say('-' * 70)
    say('If the leave-one-out effect holds and the permutation test agrees,')
    say('the link between pre-choice beta and the choice is not an artefact')
    say('of having chosen the window on the same data. If it disappears, the')
    say('naive result was largely circular and should not be reported.')
    with open(_out('loso_summary.txt'), 'w') as f:
        f.write('\n'.join(LINES))
    say(f'\nWritten to {os.path.realpath(OUTDIR)}')


if __name__ == '__main__':
    main()
