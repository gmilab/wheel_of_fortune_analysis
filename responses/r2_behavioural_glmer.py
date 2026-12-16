#!/usr/bin/env python
"""
R2.5, R2.6, R2.9 — behavioural models rebuilt as GLMER, fully reported
======================================================================
Three related reviewer comments, all on the behavioural analyses:

R2.5  Figure 1E-F uses the wrong dependent variable. The panels are described
      as proportions of high vs low risk choice but the y-axis reads
      "Proportion of previous outcomes", and the low/high points are not
      independent since p(high) = 1 - p(low). The reviewer asks for
      P(high-risk choice) modelled by previous outcome instead.

R2.6  The win-stay effect needs recoding with previous CHOICE TYPE as well as
      previous outcome, so it can be distinguished from a general
      outcome-dependent effect. The reviewer also asks whether the same
      stimulus feature (colour) was repeated.

R2.9  Choices are binary, so a mixed-effects LOGISTIC regression is required,
      not LMER. All model equations, coefficients, test statistics, degrees of
      freedom, confidence intervals and effect sizes must be reported, along
      with software versions.

MODELS
------
  m1_risk_level     chose_high_risk ~ risk_level + (1|subject)
                    Replaces the Fig 1C analysis. risk_level is the design's
                    imbalance (slightly vs highly imbalanced).

  m2_prev_outcome   chose_high_risk ~ prev_won + (1|subject)
                    R2.5's requested analysis: does the previous outcome
                    predict the current choice?

  m3_winstay        chose_high_risk ~ prev_won * prev_high_risk + (1|subject)
                    R2.6. The INTERACTION is the win-stay effect proper: a
                    win only counts as "stay" if the previous choice was also
                    high risk. A main effect of prev_won without the
                    interaction would be a general outcome effect, not
                    win-stay.

  m4_full           adds colour and side repetition, so the effect cannot be
                    explained by a tendency to repeat the same button or
                    colour (R2.6's stimulus-feature question, and R3.3's
                    request for laterality/colour bias regressors).

All are fitted with family='binomial'. Odds ratios are reported as the effect
size, with profile confidence intervals from pymer4.

Only imbalanced trials are modelled: on balanced wheels both options pay the
same, so there is no high- or low-risk option to choose.

READ/WRITE POLICY
-----------------
Reads only the trial table under ${WOF_WORK}/; writes ONLY there.

Run on gmi-c02:
  ${WOF_PYTHON}/miniconda3/envs/seeg_analysis/bin/python r2_behavioural_glmer.py

Adrian Aleman, September 2026
"""

import os
import glob
import sys
import contextlib
import io
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from pymer4.models import Lmer

# ---------------------------------------------------------------------------

TRIAL_TABLE = ('${WOF_WORK}/wof_revision/derivatives/trial_table/'
               'trial_table.csv')
# Sample is taken from the processed directory so it matches the neural
# analyses: the participants with usable EEG, first session only.
PROCESSED_DIR = '${WOF_SOURCE}/wof/analysis/subject_specific'
OUTDIR = '${WOF_WORK}/wof_revision/derivatives/r2_behavioural'

MODELS = [
    ('m1_risk_level',
     'chose_high_risk ~ highly_imbalanced + (1|subject)',
     'Choice by design imbalance (replaces Fig 1C)'),
    ('m2_prev_outcome',
     'chose_high_risk ~ prev_won + (1|subject)',
     'R2.5: previous outcome predicts current choice'),
    ('m3_winstay',
     'chose_high_risk ~ prev_won * prev_high_risk + (1|subject)',
     'R2.6: win-stay is the interaction, not the main effect'),
    ('m4_full',
     'chose_high_risk ~ prev_won * prev_high_risk + repeated_colour '
     '+ chose_left + (1|subject)',
     'R2.6/R3.3: controlling colour and side repetition'),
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


def fit_glmer(formula, data):
    with contextlib.redirect_stdout(io.StringIO()), \
         contextlib.redirect_stderr(io.StringIO()):
        m = Lmer(formula, data=data, family='binomial')
        m.fit(summarize=False)
        s = m.summary()
    return m, s


def main():
    outdir = _assert_safe_outdir()
    print(f'Reading : {TRIAL_TABLE}')
    print(f'Writing : {outdir}\n')

    if not os.path.exists(TRIAL_TABLE):
        sys.exit('Trial table not found. Run build_trial_table.py first.')
    d = pd.read_csv(TRIAL_TABLE)

    # Match the neural analyses: participants with usable EEG, first session.
    eeg = sorted(x for x in os.listdir(PROCESSED_DIR)
                 if os.path.isdir(os.path.join(PROCESSED_DIR, x))
                 and glob.glob(os.path.join(PROCESSED_DIR, x, '*',
                                            '*_wof_annotated-raw.fif')))
    dropped = sorted(set(d['subject']) - set(eeg))
    d = d[d['subject'].isin(eeg)].copy()
    first = d.groupby('subject')['session'].transform('min')
    n_before = len(d)
    d = d[d['session'] == first].copy()
    print(f'{len(eeg)} participants with EEG'
          + (f'; dropped {dropped} (no EEG)' if dropped else ''))
    if len(d) < n_before:
        print(f'  first session only: {n_before} -> {len(d)} trials')

    # Imbalanced trials only: balanced wheels have no risky option.
    d = d[d['risk'] != 'neutral'].copy()

    # Design imbalance: the highly imbalanced wheels are the ones where the
    # winning probabilities are most unequal.
    d['highly_imbalanced'] = (d['chosen_prob'].round(2)
                              .isin([0.10, 0.90])).astype(int)
    d['prev_won'] = d['prev_won'].astype('float')
    # prev_risk_num is 0 when the PREVIOUS trial was balanced, where no risky
    # option existed. Treating that as "not high risk" would pool it with
    # genuine low-risk choices and contaminate the win-stay interaction, so
    # those trials are excluded from the history models instead.
    d['prev_high_risk'] = np.where(d['prev_risk_num'] > 0, 1.0,
                          np.where(d['prev_risk_num'] < 0, 0.0, np.nan))
    d.loc[d['prev_risk_num'].isna(), 'prev_high_risk'] = np.nan
    n_neutral_prev = int((d['prev_risk_num'] == 0).sum())
    if n_neutral_prev:
        print(f'  {n_neutral_prev} trials follow a balanced trial and are '
              f'excluded from the history models')

    for c in ('prev_won', 'prev_high_risk', 'repeated_colour'):
        if c in d.columns:
            d[c] = d[c].astype('float')

    print(f'{d["subject"].nunique()} participants, {len(d)} imbalanced trials')
    print(f'high-risk choices: {d["chose_high_risk"].mean()*100:.1f}%\n')

    lines = ['R2.5 / R2.6 / R2.9 - behavioural models (GLMER)', '=' * 64, '',
             'Mixed-effects LOGISTIC regression (family = binomial), because',
             'the dependent variable is a binary choice. Participant enters as',
             'a random intercept. Only imbalanced trials are modelled, since',
             'balanced wheels offer no risky option.',
             '',
             f'Participants: {d["subject"].nunique()}   '
             f'Imbalanced trials: {len(d)}   '
             f'High-risk choices: {d["chose_high_risk"].mean()*100:.1f}%', '']
    tables = []

    for name, formula, purpose in MODELS:
        print('=' * 64)
        print(f'{name}   {purpose}')
        print(f'  {formula}')
        print('=' * 64)

        terms = [t for t in ['prev_won', 'prev_high_risk', 'repeated_colour',
                             'chose_left', 'highly_imbalanced']
                 if t in formula]
        sub = d.dropna(subset=terms + ['chose_high_risk', 'subject']).copy()
        print(f'  n = {len(sub)} trials, {sub["subject"].nunique()} participants')

        try:
            m, s = fit_glmer(formula, sub)
        except Exception as exc:
            print(f'  MODEL FAILED: {exc}')
            lines += [f'{name}: model failed - {exc}', '']
            continue

        s = s.copy()
        s.index.name = 'term'
        s = s.reset_index()
        # pymer4 reports log-odds for binomial models; add odds ratios
        if 'Estimate' in s.columns:
            s['OR'] = np.exp(s['Estimate'])
            if '2.5_ci' in s.columns:
                s['OR_2.5_ci'] = np.exp(s['2.5_ci'])
                s['OR_97.5_ci'] = np.exp(s['97.5_ci'])
        s['model'] = name
        s['formula'] = formula
        s['n_trials'] = len(sub)
        s['n_subjects'] = sub['subject'].nunique()
        tables.append(s)

        print(s.to_string(index=False))
        lines.append(f'{name}   {purpose}')
        lines.append(f'  {formula}')
        lines.append(f'  n = {len(sub)} trials, '
                     f'{sub["subject"].nunique()} participants')
        lines.append(s.to_string(index=False))
        lines.append('')

    if tables:
        allt = pd.concat(tables, ignore_index=True)
        allt.to_csv(_out('glmer_coefficients.csv'), index=False)

    # ---- descriptive figure replacing Fig 1E-F ----
    # DV is P(high-risk choice), which is the quantity actually modelled;
    # the original panels plotted proportions of previous outcomes.
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.6), sharey=True)

    sub = d.dropna(subset=['prev_won'])
    g = (sub.groupby(['subject', 'prev_won'])['chose_high_risk']
         .mean().unstack())
    ax = axes[0]
    for i, col in enumerate(g.columns):
        ax.scatter(np.full(len(g), i) + np.random.uniform(-.06, .06, len(g)),
                   g[col], s=32, color=['#c1272d', '#0b7fab'][i], zorder=3)
    for _, r in g.dropna().iterrows():
        ax.plot([0, 1], [r[g.columns[0]], r[g.columns[1]]], color='0.75',
                lw=0.8, zorder=1)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(['Previous loss', 'Previous win'])
    ax.set_ylabel('P(high-risk choice)')
    ax.set_title('By previous outcome', fontsize=9)

    sub2 = d.dropna(subset=['prev_won', 'prev_high_risk'])
    g2 = (sub2.groupby(['subject', 'prev_high_risk',
                        'prev_won'])['chose_high_risk'].mean()
          .unstack(['prev_high_risk', 'prev_won']))
    ax = axes[1]
    labels, xs = [], []
    for k, col in enumerate(g2.columns):
        prev_hr, prev_w = col
        ax.scatter(np.full(len(g2), k) + np.random.uniform(-.06, .06, len(g2)),
                   g2[col], s=32, zorder=3,
                   color=['#c1272d', '#0b7fab'][int(prev_w)])
        labels.append(f'{"high" if prev_hr else "low"}\n'
                      f'{"win" if prev_w else "loss"}')
        xs.append(k)
    ax.set_xticks(xs)
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_title('By previous choice type and outcome', fontsize=9)

    for ax in axes:
        ax.set_ylim(-0.02, 1.02)
        for s_ in ('top', 'right'):
            ax.spines[s_].set_visible(False)
    fig.suptitle('Probability of choosing the high-risk option '
                 '(imbalanced trials)', fontsize=10)
    fig.tight_layout()
    fig.savefig(_out('behavioural_choice.png'), dpi=300)
    fig.savefig(_out('behavioural_choice.pdf'))

    lines += ['NOTES FOR THE RESPONSE', '-' * 64,
              'R2.5: the dependent variable is now P(high-risk choice), so the',
              'non-independence of the original panels no longer applies -',
              'p(low) is simply its complement and is not plotted separately.',
              '',
              'R2.6: win-stay is the prev_won x prev_high_risk INTERACTION.',
              'A main effect of prev_won alone would be a general',
              'outcome-dependent effect, which is precisely the alternative',
              'the reviewer raises. m4 additionally controls colour and side',
              'repetition.',
              '',
              'R2.9: coefficients are log-odds; odds ratios and their',
              'confidence intervals are given alongside. Software versions',
              'should be reported in the Methods.']

    with open(_out('summary.txt'), 'w') as f:
        f.write('\n'.join(lines))
    print('\n'.join(lines[-16:]))
    print(f'\nWritten to {outdir}')


if __name__ == '__main__':
    main()
