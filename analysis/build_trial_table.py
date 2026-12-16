#!/usr/bin/env python
"""
Trial-level design matrix  (INT.1)
==================================
Builds one row per trial carrying probability, reward magnitude, expected
value, variance, conventional RPE and counterfactual RPE for both the chosen
and unchosen option, plus choice-history and side/colour bias regressors.

This single artefact unblocks six reviewer requests:
  R1.7  model probability, magnitude, variance and EV explicitly
  R2.3  compute trial-wise PE and test whether VS signal scales with it
  R2.4  report the risk-EV correlation; if low, dissociate their contributions
  R2.10 let conventional and counterfactual RPE compete for variance
  R2.11 fit an RL / value-updating model
  R3.3  per-participant EU model + colour and laterality bias regressors

It also answers R2's minor request for the exact trial-type breakdown, and
reports the design-level check that gates R2.4.

DEFINITIONS
-----------
For an option with win probability p and payoff m (losing pays 0):
    EV       = p * m
    variance = p * (1 - p) * m^2
    SD       = sqrt(variance)          <- the usual economic "risk" measure

"Risk" in the original pipeline is `risk_numeric = selected_amount -
alternate_amount`, i.e. a REWARD-MAGNITUDE DIFFERENCE, not variance. Both are
carried here so the manuscript's operationalisation can be compared against the
economic one - this is the substance of R1.7.

    conventional RPE = reward_received - EV(chosen)
    counterfactual RPE = reward_received - reward_foregone
        where reward_foregone is what the UNCHOSEN option would have paid on
        this trial. The wheel outcome determines one winning colour, so the
        unchosen option pays its magnitude exactly when the chosen one loses.

READ/WRITE POLICY
-----------------
Reads from the source data tree; writes ONLY under ${WOF_WORK}/.

Runs in the `seeg` environment: numpy, pandas, scipy, pyyaml. No R.

Adrian Aleman, August 2026
"""

import os
import sys
import numpy as np
import pandas as pd
import yaml
from scipy.stats import pearsonr, spearmanr

# ---------------------------------------------------------------------------

BEHAVIOURAL = ('${WOF_SOURCE}/seeg/analysis/wof/metadata/'
               'wof_behavioural_data_compiled.csv')
WHEELS = '${WOF_SOURCE}/seeg/analysis/wof/scripts/wof_wheels.yaml'
OUTDIR = '${WOF_WORK}/wof_revision/derivatives/trial_table'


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
# Wheel-level quantities
# ---------------------------------------------------------------------------

def wheel_table(wheels):
    """One row per wheel per option, with p, magnitude, EV, variance."""
    rows = []
    for name, w in wheels.items():
        p1 = float(w['fraction_color1'])
        for colour, p, m in [(1, p1, w['color1_reward']),
                             (2, 1 - p1, w['color2_reward'])]:
            rows.append({
                'wheel': name,
                'colour': colour,
                'prob': p,
                'magnitude': float(m),
                'ev': p * float(m),
                'variance': p * (1 - p) * float(m) ** 2,
                'num_trials': w['num_trials'],
            })
    d = pd.DataFrame(rows)
    d['sd'] = np.sqrt(d['variance'])
    return d


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    outdir = _assert_safe_outdir()
    print(f'Reading  : {BEHAVIOURAL}')
    print(f'           {WHEELS}')
    print(f'Writing  : {outdir}\n')

    with open(WHEELS) as f:
        wheels = yaml.safe_load(f)['wheels']
    wt = wheel_table(wheels)

    # ---- design-level summary (answers R2's minor trial-breakdown request) --
    print('=' * 70)
    print('WHEEL / DESIGN SUMMARY')
    print('=' * 70)
    for name, w in wheels.items():
        p1 = float(w['fraction_color1'])
        ev1, ev2 = p1 * w['color1_reward'], (1 - p1) * w['color2_reward']
        print(f"{name:12s} n={w['num_trials']:3d}  "
              f"c1: p={p1:.3f} m={w['color1_reward']:3d} EV={ev1:6.2f}   |   "
              f"c2: p={1-p1:.3f} m={w['color2_reward']:3d} EV={ev2:6.2f}")
    print(f"{'TOTAL':12s} n={sum(w['num_trials'] for w in wheels.values()):3d}")
    wt.to_csv(_out('wheel_properties.csv'), index=False)

    if not os.path.exists(BEHAVIOURAL):
        sys.exit(f'\nBehavioural file not found: {BEHAVIOURAL}\n'
                 'Locate the compiled behavioural CSV and update BEHAVIOURAL.')

    beh = pd.read_csv(BEHAVIOURAL)
    print(f'\nBehavioural rows: {len(beh)}, '
          f'participants: {beh["subject"].nunique()}')
    print(f'Columns: {list(beh.columns)}\n')

    required = {'subject', 'trial', 'wheel', 'selection', 'outcome',
                'selected_amount', 'alternate_amount', 'risk', 'risk_numeric',
                'win_lose'}
    missing = required - set(beh.columns)
    if missing:
        sys.exit(f'Behavioural file is missing expected columns: {missing}')

    d = beh.copy()
    d['unselected'] = np.where(d['selection'] == 1, 2, 1)

    # ---- attach chosen / unchosen option properties -------------------------
    for role, colcol in [('chosen', 'selection'), ('unchosen', 'unselected')]:
        m = wt.rename(columns={
            'prob': f'{role}_prob', 'magnitude': f'{role}_magnitude',
            'ev': f'{role}_ev', 'variance': f'{role}_variance',
            'sd': f'{role}_sd'})
        d = d.merge(m[['wheel', 'colour', f'{role}_prob', f'{role}_magnitude',
                       f'{role}_ev', f'{role}_variance', f'{role}_sd']],
                    left_on=['wheel', colcol], right_on=['wheel', 'colour'],
                    how='left').drop(columns='colour')

    unmatched = d['chosen_ev'].isna().sum()
    if unmatched:
        print(f'WARNING: {unmatched} trials could not be matched to a wheel '
              f'({sorted(d.loc[d["chosen_ev"].isna(), "wheel"].unique())})')

    # ---- derived design quantities -----------------------------------------
    d['ev_difference'] = d['chosen_ev'] - d['unchosen_ev']
    d['sd_difference'] = d['chosen_sd'] - d['unchosen_sd']
    d['prob_difference'] = d['chosen_prob'] - d['unchosen_prob']
    d['magnitude_difference'] = d['chosen_magnitude'] - d['unchosen_magnitude']
    d['chose_higher_ev'] = (d['ev_difference'] > 0).astype(int)
    d['chose_higher_variance'] = (d['sd_difference'] > 0).astype(int)

    # ---- outcomes and prediction errors ------------------------------------
    d['won'] = (d['win_lose'] == 'win').astype(int)
    d['reward_received'] = np.where(d['won'] == 1, d['chosen_magnitude'], 0.0)
    # The wheel lands on exactly one colour: if the chosen option lost, the
    # unchosen option would have paid its magnitude, and vice versa.
    d['reward_foregone'] = np.where(d['won'] == 1, 0.0, d['unchosen_magnitude'])

    d['rpe_conventional'] = d['reward_received'] - d['chosen_ev']
    d['rpe_counterfactual'] = d['reward_received'] - d['reward_foregone']
    d['regret_trial'] = (d['rpe_counterfactual'] < 0).astype(int)

    # ---- history and bias regressors (R2.6, R3.3) ---------------------------
    d = d.sort_values(['subject', 'session', 'trial']).reset_index(drop=True)
    g = d.groupby(['subject', 'session'], sort=False)
    d['prev_won'] = g['won'].shift(1)
    d['prev_risk_num'] = g['risk_numeric'].shift(1)
    d['prev_selection'] = g['selection'].shift(1)
    d['prev_reward'] = g['reward_received'].shift(1)
    d['prev_rpe_counterfactual'] = g['rpe_counterfactual'].shift(1)
    d['repeated_colour'] = (d['selection'] == d['prev_selection']).astype(float)
    d.loc[d['prev_selection'].isna(), 'repeated_colour'] = np.nan
    # Colour 1 was presented on the left, colour 2 on the right (Methods)
    d['chose_left'] = (d['selection'] == 1).astype(int)
    d['chose_high_risk'] = (d['risk'] == 'high').astype(int)

    keep = ['subject', 'session', 'trial', 'wheel', 'selection', 'outcome',
            'risk', 'risk_numeric', 'win_lose', 'won',
            'chosen_prob', 'chosen_magnitude', 'chosen_ev', 'chosen_variance',
            'chosen_sd',
            'unchosen_prob', 'unchosen_magnitude', 'unchosen_ev',
            'unchosen_variance', 'unchosen_sd',
            'ev_difference', 'sd_difference', 'prob_difference',
            'magnitude_difference', 'chose_higher_ev', 'chose_higher_variance',
            'reward_received', 'reward_foregone',
            'rpe_conventional', 'rpe_counterfactual', 'regret_trial',
            'prev_won', 'prev_risk_num', 'prev_reward',
            'prev_rpe_counterfactual', 'repeated_colour', 'chose_left',
            'chose_high_risk']
    if 'decision_time' in d.columns:
        keep.append('decision_time')
    trial_table = d[[c for c in keep if c in d.columns]]
    trial_table.to_csv(_out('trial_table.csv'), index=False)
    print(f'Trial table written: {len(trial_table)} rows, '
          f'{trial_table.shape[1]} columns')

    # ---- THE GATING CHECK for R2.4 -----------------------------------------
    print('\n' + '=' * 70)
    print('R2.4 — HOW CORRELATED ARE RISK AND EXPECTED VALUE?')
    print('=' * 70)

    pairs = [
        ('risk_numeric (manuscript risk)', 'chosen_ev', 'EV of chosen option'),
        ('risk_numeric (manuscript risk)', 'chosen_sd', 'SD of chosen option'),
        ('chosen_sd (economic risk)', 'chosen_ev', 'EV of chosen option'),
        ('chosen_prob', 'chosen_magnitude', 'magnitude of chosen option'),
    ]
    colmap = {'risk_numeric (manuscript risk)': 'risk_numeric',
              'chosen_sd (economic risk)': 'chosen_sd',
              'chosen_prob': 'chosen_prob'}

    lines = []
    for a_label, b_col, b_label in pairs:
        a_col = colmap.get(a_label, a_label)
        sub = trial_table[[a_col, b_col]].dropna()
        if len(sub) < 10 or sub[a_col].nunique() < 2 or sub[b_col].nunique() < 2:
            continue
        r, p = pearsonr(sub[a_col], sub[b_col])
        rho, _ = spearmanr(sub[a_col], sub[b_col])
        msg = (f'{a_label:32s} vs {b_label:28s} '
               f'r = {r:+.3f}  rho = {rho:+.3f}  (n = {len(sub)})')
        print(msg)
        lines.append(msg)

    # Imbalanced trials only - where the risk manipulation actually applies
    imb = trial_table[trial_table['risk'] != 'neutral']
    if len(imb) > 10:
        r, _ = pearsonr(imb['risk_numeric'], imb['chosen_ev'])
        msg = (f'\nImbalanced trials only: risk_numeric vs chosen EV '
               f'r = {r:+.3f} (n = {len(imb)})')
        print(msg)
        lines.append(msg)

    print('\nInterpretation: |r| below about 0.5 means risk and EV can be '
          'entered\nas separate predictors and their contributions '
          'dissociated (R2.4).\nAbove that, they are collinear and the '
          'response must say so explicitly.')

    # ---- trial-type breakdown (R2 minor comment) ---------------------------
    print('\n' + '=' * 70)
    print('TRIAL-TYPE BREAKDOWN PER PARTICIPANT')
    print('=' * 70)
    bd = (trial_table.groupby(['wheel'])
          .agg(trials=('trial', 'size'),
               participants=('subject', 'nunique'),
               pct_high_risk=('chose_high_risk', 'mean'))
          .reset_index())
    bd['pct_high_risk'] = (bd['pct_high_risk'] * 100).round(1)
    print(bd.to_string(index=False))
    bd.to_csv(_out('trial_type_breakdown.csv'), index=False)

    # ---- RPE sanity checks --------------------------------------------------
    print('\n' + '=' * 70)
    print('PREDICTION-ERROR SANITY CHECKS')
    print('=' * 70)
    rr, _ = pearsonr(trial_table['rpe_conventional'].fillna(0),
                     trial_table['rpe_counterfactual'].fillna(0))
    print(f'conventional RPE vs counterfactual RPE: r = {rr:+.3f}')
    print(f'  conventional   : mean {trial_table.rpe_conventional.mean():+.2f}, '
          f'range [{trial_table.rpe_conventional.min():.1f}, '
          f'{trial_table.rpe_conventional.max():.1f}]')
    print(f'  counterfactual : mean {trial_table.rpe_counterfactual.mean():+.2f}, '
          f'range [{trial_table.rpe_counterfactual.min():.1f}, '
          f'{trial_table.rpe_counterfactual.max():.1f}]')
    print('\nIf these two are highly correlated they cannot compete for '
          'variance\nin the same model (R2.10) - that would need saying in the '
          'response.')

    with open(_out('summary.txt'), 'w') as f:
        f.write('Trial table summary\n' + '=' * 40 + '\n\n')
        f.write(f'rows: {len(trial_table)}\n')
        f.write(f'participants: {trial_table["subject"].nunique()}\n\n')
        f.write('Risk / EV correlations (R2.4):\n')
        f.write('\n'.join(lines) + '\n\n')
        f.write(f'conventional vs counterfactual RPE: r = {rr:+.3f}\n')

    print(f'\nWritten to {outdir}')


if __name__ == '__main__':
    main()
