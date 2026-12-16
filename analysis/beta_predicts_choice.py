#!/usr/bin/env python
"""
Does single-trial VS beta predict the choice being made?
========================================================
Everything tested so far asks whether the OUTCOME signal predicts the NEXT
trial - a weak link, with a whole trial in between, and it has come out null
about twenty times. This asks a different and more plausible question, in the
epoch where the causal direction is right:

    does beta activity around the moment of choice predict WHICH option is
    chosen on that same trial, over and above the odds on the wheel?

The manuscript already reports that beta scales with risk level across
conditions. What it has not shown is whether beta predicts choice TRIAL BY
TRIAL within a participant - which is the claim that needs single-trial
intracranial data and cannot be made from fMRI (Reviewer 1, comment 2).

Models (mixed-effects logistic regression, participant random intercept,
imbalanced trials only, choice-locked epochs):

  1  chose_high_risk ~ beta_z + (1|participant)
  2  chose_high_risk ~ beta_z + highly_imbalanced + (1|participant)
     the test that matters: does beta add anything beyond the wheel's odds?
  3  as 2, with a random slope for beta, if it converges

Beta is the mean normalised envelope over a pre-choice window. Three windows
are reported: -300 to 0 ms (the suppression the manuscript describes),
-300 to +300 ms (the full span), and 0 to +300 ms (post-choice, which should
be weaker if the signal is about making the decision rather than registering
it).

Reads the source beta epochs; writes only under the working tree.

  ${WOF_PYTHON}/miniconda3/envs/seeg_analysis/bin/python beta_predicts_choice.py
"""

import contextlib
import glob
import io
import os
import sys

import numpy as np
import pandas as pd
from pymer4.models import Lmer

BETA_DIR = ('${WOF_SOURCE}/wof/analysis/striatum_only_revisedSept2026/'
            'beta_band/subject_specific_epochs')
TRIAL_TABLE = ('${WOF_WORK}/wof_revision/derivatives/trial_table/'
               'trial_table.csv')
OUTDIR = '${WOF_WORK}/wof_revision/derivatives/beta_choice'
WINDOWS = [('pre-choice', -0.3, 0.0),
           ('around choice', -0.3, 0.3),
           ('post-choice', 0.0, 0.3)]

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


def fit(formula, data, terms):
    try:
        with contextlib.redirect_stdout(io.StringIO()), \
             contextlib.redirect_stderr(io.StringIO()):
            m = Lmer(formula, data=data, family='binomial')
            m.fit(summarize=False)
            s = m.summary()
    except Exception as exc:
        say(f'      FAILED: {str(exc)[:80]}')
        return None
    for t in terms:
        if t not in s.index:
            continue
        r = s.loc[t]
        say(f'      {t:20s} OR = {r["OR"]:.3f} '
            f'[{r["OR_2.5_ci"]:.3f}, {r["OR_97.5_ci"]:.3f}], '
            f'z = {r["Z-stat"]:+.2f}, p = {r["P-val"]:.4f}')
    return s


def main():
    files = sorted(glob.glob(os.path.join(BETA_DIR,
                                          '*_striatum_betaband_epochs.csv')))
    if not files:
        sys.exit(f'no beta epoch files under {BETA_DIR}')
    say(f'Reading {len(files)} beta epoch files')

    tt = pd.read_csv(TRIAL_TABLE)
    tt = tt[tt.session == tt.groupby('subject').session.transform('min')]

    frames = []
    for f in files:
        df = pd.read_csv(f)
        col = next((c for c in df.columns
                    if 'envelope' in c or 'beta' in c.lower()), None)
        if col is None or 'condition' not in df.columns:
            say(f'  skipped {os.path.basename(f)}: columns '
                f'{list(df.columns)[:6]}')
            continue
        # three events per trial in order (selection, spinner, outcome), so
        # the trial number must be derived BEFORE filtering to spinner rows
        df['trial'] = (df.epoch // 3 + 1).astype(int)
        df = df[df.condition.str.contains('spinner')]      # choice-locked
        frames.append(df.rename(columns={col: 'beta'})[
            ['subject', 'session', 'trial', 'time', 'beta', 'condition']])
    e = pd.concat(frames, ignore_index=True)
    say(f'{e.subject.nunique()} participants, '
        f'{e.drop_duplicates(["subject","session","trial"]).shape[0]} '
        f'choice-locked trials before merging')

    d0 = e.merge(tt[['subject', 'session', 'trial', 'chose_high_risk', 'risk',
                     'wheel']],
                 on=['subject', 'session', 'trial'], how='inner')
    d0 = d0[d0.risk != 'neutral']
    d0['highly_imbalanced'] = d0.wheel.str.startswith('unbal').astype(int)

    say('\nDoes beta at choice predict the choice?')
    say('=' * 66)
    rows = []
    for lab, lo, hi in WINDOWS:
        w = d0[(d0.time >= lo) & (d0.time < hi)]
        tm = (w.groupby(['subject', 'session', 'trial', 'chose_high_risk',
                         'highly_imbalanced'])['beta'].mean()
              .reset_index(name='beta'))
        tm['beta_z'] = (tm.beta - tm.beta.mean()) / tm.beta.std()
        say(f'\n{lab}  ({lo} to {hi} s), {len(tm)} trials, '
            f'{tm.subject.nunique()} participants')
        say('   1  chose_high_risk ~ beta_z + (1|subject)')
        s1 = fit('chose_high_risk ~ beta_z + (1|subject)', tm, ['beta_z'])
        say('   2  + the odds on the current wheel')
        s2 = fit('chose_high_risk ~ beta_z + highly_imbalanced + (1|subject)',
                 tm, ['beta_z', 'highly_imbalanced'])
        if s2 is not None and 'beta_z' in s2.index:
            rows.append({'window': lab, 'tmin': lo, 'tmax': hi,
                         'OR': s2.loc['beta_z', 'OR'],
                         'p': s2.loc['beta_z', 'P-val'], 'n': len(tm)})
        say('   3  with a random slope for beta')
        fit('chose_high_risk ~ beta_z + highly_imbalanced '
            '+ (1 + beta_z|subject)', tm, ['beta_z'])

    if rows:
        pd.DataFrame(rows).to_csv(_out('beta_choice_results.csv'), index=False)
    say('\nREADING THIS')
    say('-' * 66)
    say('Model 2 is the test: does beta predict the choice once the wheel is')
    say('accounted for? A pre-choice effect there would be a genuine')
    say('single-trial neural-behavioural link, of the kind fMRI cannot')
    say('provide. Three windows are reported, so treat a single significant')
    say('one with caution.')
    with open(_out('summary.txt'), 'w') as f:
        f.write('\n'.join(LINES))
    say(f'\nWritten to {os.path.realpath(OUTDIR)}')


if __name__ == '__main__':
    main()
