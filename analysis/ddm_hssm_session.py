#!/usr/bin/env python
"""
VS beta as a continuous trial-level regressor on the DDM parameters
===================================================================
Rationale: a median split, or any binning of beta, is coarser than the
data allow. PyDDM cannot avoid it, because it solves the Fokker-Planck
equation once per distinct combination of conditions, so a continuous
regressor means one solve per trial.

HSSM evaluates the likelihood PER TRIAL instead, so beta enters as a real
number with no binning at all. This is the standard approach for relating
single-trial neural measures to decision parameters (Cavanagh et al. 2011;
Frank et al. 2015; Wiecki, Sofer & Frank 2013), where the regression
coefficient weights the parameter by the value of the neural measure on that
specific trial.

Stimulus coding: upper boundary = risky choice, lower = safe, so a negative
drift means a preference for the safe option.

MODEL (fixed in advance)
  v ~ 1 + beta_z + highly_imbalanced + (1 | participant)
  a ~ 1 + beta_z + (1 | participant)
  t ~ 1 + beta_z + (1 | participant)
  z   free intercept

beta_z is the VS beta amplitude in the pre-choice window, z-scored within
participant, entered continuously. The highly_imbalanced term on drift is the
sanity check: choice is strongly driven by the odds, so that coefficient
should be clearly negative.

WHAT TO COMPARE IT WITH. The binned analyses gave, on drift:
  median split   b = -0.357, p = 0.001   (two-stage, LMER)
  three levels   b = -0.193, p = 0.008   (trend across levels)
  coefficient    b = -0.09 to -0.10, p = 0.037 to 0.17 (PyDDM, binned)
If the continuous fit agrees, the effect is not an artefact of binning.

Run in the HSSM environment:
  ${WOF_WORK}/software/envs/ddmgpu/bin/python ddm_hssm_beta.py
"""

import os
os.environ.setdefault('XLA_FLAGS',
                      '--xla_force_host_platform_device_count=4')

import argparse
import glob
import sys

import numpy as np
import pandas as pd

BETA_DIR = ('${WOF_SOURCE}/wof/analysis/striatum_only_revisedSept2026/'
            'beta_band/subject_specific_epochs')
TRIAL_TABLE = ('${WOF_WORK}/wof_revision/derivatives/trial_table/'
               'trial_table.csv')
PROCESSED_DIR = '${WOF_SOURCE}/wof/analysis/subject_specific'
OUTDIR = '${WOF_WORK}/wof_revision/derivatives/ddm_beta'
MIN_RT = 0.2

_ap = argparse.ArgumentParser()
_ap.add_argument('--win-lo', type=float, default=-0.12)
_ap.add_argument('--draws', type=int, default=2000)
_ap.add_argument('--tune', type=int, default=2000)
_ap.add_argument('--on', default='t', choices=['t','a','v','none'])
_ap.add_argument('--tag', default='')
_A = _ap.parse_args()
WINDOW = (_A.win_lo, 0.0)

INCLUDE = [
    {'name': 'v', 'formula':
     'v ~ 1 + beta_z + highly_imbalanced + tz + (1|participant_id)'
     if _A.on == 'v' else
     'v ~ 1 + beta_z + highly_imbalanced + (1|participant_id)'},
    {'name': 'a', 'formula':
     'a ~ 1 + tz + (1|participant_id)' if _A.on == 'a' else
     'a ~ 1 + (1|participant_id)'},
]
if _A.on == 't':
    INCLUDE.append({'name': 't',
                    'formula': 't ~ 1 + tz + (1|participant_id)'})
FIXED = ['v_Intercept', 'v_beta_z', 'v_highly_imbalanced', 'v_tz',
         'a_Intercept', 'a_tz', 't', 't_Intercept', 't_tz', 'z']


def _out(name):
    real = os.path.realpath(OUTDIR)
    if not real.startswith('${WOF_WORK}/'):
        sys.exit('refusing to write outside Adrian\'s tree')
    os.makedirs(real, exist_ok=True)
    return os.path.join(real, name)


def load_beta():
    """One pre-choice beta value per trial, as in the PyDDM analyses."""
    rows = []
    for f in sorted(glob.glob(os.path.join(
            BETA_DIR, '*_striatum_betaband_epochs.csv'))):
        d = pd.read_csv(f)
        d = d[d.condition.astype(str).str.contains('spinner')]
        if d.empty:
            continue
        d = d[(d.time >= WINDOW[0]) & (d.time <= WINDOW[1])]
        d['trial'] = d.epoch // 3 + 1
        rows.append(d.groupby(['subject', 'session', 'trial'])
                    .amplitude_envelope_normalized.mean().reset_index()
                    .rename(columns={
                        'amplitude_envelope_normalized': 'beta'}))
    return pd.concat(rows, ignore_index=True)


def load_data():
    eeg = [s for s in os.listdir(PROCESSED_DIR)
           if glob.glob(os.path.join(PROCESSED_DIR, s, '*',
                                     '*_wof_annotated-raw.fif'))]
    tt = pd.read_csv(TRIAL_TABLE)
    tt = tt[tt.subject.isin(eeg)]
    tt = tt[tt.session == tt.groupby('subject').session.transform('min')]
    d = tt.merge(load_beta(), on=['subject', 'session', 'trial'],
                 how='inner')
    d = d[(d.risk != 'neutral')].dropna(subset=['beta', 'decision_time'])
    n0 = len(d)
    d = d[d.decision_time >= MIN_RT].copy()
    d['beta_z'] = d.groupby('subject').beta.transform(
        lambda s: (s - s.mean()) / (s.std() if s.std() else 1))
    d['tz'] = d.groupby('subject').trial.transform(
        lambda x: (x - x.mean()) / (x.std() if x.std() else 1))
    out = pd.DataFrame({
        'tz': d.tz.values,
        'rt': d.decision_time.values,
        'response': np.where(d.chose_high_risk.values == 1, 1, -1),
        'beta_z': d.beta_z.values,
        'highly_imbalanced':
            d.wheel.str.startswith('unbal').astype(int).values,
        'participant_id': pd.Categorical(d.subject).codes,
        'subject': d.subject.values,
    })
    print(f'{out.subject.nunique()} participants, {len(out)} trials '
          f'({n0 - len(out)} excluded with RT < {MIN_RT} s)')
    print(f'beta window {WINDOW[0]} to {WINDOW[1]} s, entered continuously '
          f'(no binning)')
    print(f'beta_z range {out.beta_z.min():+.2f} to {out.beta_z.max():+.2f}, '
          f'{out.beta_z.nunique()} distinct values')
    print(f'high-risk choices: {(out.response == 1).mean():.3f}')
    return out


def main():
    import hssm
    import arviz as az

    data = load_data()
    model = hssm.HSSM(
        data=data[['rt', 'response', 'beta_z', 'highly_imbalanced', 'tz',
                   'participant_id']],
        model='ddm', include=INCLUDE)
    print('\nFitting - this can take 20-60 min on CPU ...', flush=True)
    idata = model.sample(sampler='numpyro', chains=4, draws=_A.draws,
                         tune=_A.tune, target_accept=0.9)

    keep = [v for v in FIXED if v in idata.posterior]
    summ = az.summary(idata, var_names=keep, hdi_prob=0.95)
    post = idata.posterior
    summ['P(<0)'] = [float((post[v] < 0).mean()) for v in summ.index]

    cols = ['mean', 'sd', 'hdi_2.5%', 'hdi_97.5%', 'P(<0)', 'r_hat',
            'ess_bulk']
    s = summ[[c for c in cols if c in summ.columns]]
    print()
    print('Posterior summary')
    print('-' * 78)
    print(s.round(3).to_string())
    s.to_csv(_out(f'hssm_session_summary{_A.tag}.csv'))

    if 'r_hat' in s:
        bad = s[s.r_hat > 1.01]
        if len(bad):
            print(f'\nWARNING: r_hat > 1.01 for {list(bad.index)}, '
                  f'not converged')
        else:
            print('\nAll r_hat <= 1.01.')

    print()
    print('READING THIS')
    print('-' * 78)
    print('v_beta_z is the effect of interest: the change in drift per')
    print('standard deviation of pre-choice VS beta, with beta entered')
    print('continuously and no binning anywhere. A negative value means')
    print('higher beta pushes evidence towards the safe option, which is')
    print('what the binned analyses found (-0.36 median split, -0.19 trend')
    print('across three levels, -0.09 to -0.10 as a PyDDM coefficient).')
    print('P(<0) is the posterior probability that the effect is negative.')
    print('v_highly_imbalanced is the sanity check and should be clearly')
    print('negative.')
    try:
        idata.to_netcdf(_out(f'hssm_session_idata{_A.tag}.nc'))
        print(f'\nWritten to {os.path.realpath(OUTDIR)}')
    except Exception as exc:
        print(f'\n(could not save idata: {str(exc)[:60]})')


if __name__ == '__main__':
    main()
