#!/usr/bin/env python
"""
R2.11 — reinforcement-learning model of choice, with model comparison  (v3)
==========================================================================
v3 = v1 plus a MINIMAL overflow guard.

v2 attempted to bound rho, beta and lambda by squashing them through a
logistic. That was a mistake and made the fits much worse: the logistic has
vanishing gradients away from zero, so L-BFGS-B stalled and several
participants converged to identical degenerate solutions. v2's results should
be discarded.

v3 keeps v1's exponential transforms untouched and fixes only the actual
problem: rho could grow large enough for np.power(100, rho) to overflow. rho is
now capped at 3.0 (a utility exponent above 3 is not psychologically
meaningful), and the likelihood returns a large finite penalty if any
non-finite value appears. Nothing else about the fitting changes.

Reviewer 2, comment 11: the claim that low-frequency activity "may promote
updating of action values" while beta dynamics reflect "re-implementation of
those updated values" should be supported by fitting a reinforcement-learning
model to behaviour, rather than asserted.

MODEL
-----
Built on the original specification in
supplementary_analyses/rl_model/wof_rl_model.py — same six parameters, same
update rule:

    U_r = p_risky * m_risky^rho          subjective utility of each option
    U_s = p_safe  * m_safe^rho
    V_r = lambda * U_r + Q_r + kappa*(prev == risky)
    V_s = lambda * U_s + Q_s + kappa*(prev == safe)
    P(risky) = sigmoid(beta * (V_r - V_s))

    chosen option:    Q += alpha    * (r    - Q)
    unchosen option:  Q += alpha_cf * (r_cf - Q)      <- counterfactual update

WHAT THIS ADDS TO THE ORIGINAL SCRIPT
--------------------------------
1. MODEL COMPARISON. Fitting a model that contains alpha_cf does not show that
   participants learn from foregone outcomes. That requires beating a model in
   which alpha_cf is fixed at zero. Four nested models are fitted and compared
   by AIC/BIC:
       full     alpha, alpha_cf, beta, lambda, rho, kappa      (6)
       no_cf    alpha_cf fixed at 0                            (5)
       no_pers  kappa fixed at 0                               (5)
       minimal  alpha, beta only (lambda=1, rho=1, others 0)   (2)
   This comparison IS the answer to the reviewer's comment.

2. PROBABILITIES FROM THE WHEELS CONFIG. the original script hardcodes
   p_risky = 0.15 for the unbalanced wheels; wof_wheels.yaml specifies 0.10.
   Probabilities are read from the config so the discrepancy cannot propagate
   into the utilities.

3. MULTI-START FITTING. A single start from zeros on a six-parameter
   likelihood will find local minima. Each model is fitted from several random
   initialisations and the best solution kept.

4. Results are saved; the original script computes fits and discards them.

Balanced (50/50) wheels are excluded: both options pay the same, so there is
no risky option to choose.

READ/WRITE POLICY
-----------------
Reads the source behavioural CSV and wheels config; writes ONLY under
${WOF_WORK}/.

Run on gmi-c02:
  ${WOF_PYTHON}/miniconda3/envs/seeg_analysis/bin/python r2_11_rl_model.py

Adrian Aleman, September 2026
"""

import os
import glob
import sys
import argparse
import numpy as np
import pandas as pd
import yaml

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import wilcoxon

# ---------------------------------------------------------------------------

BEHAVIOURAL = ('${WOF_SOURCE}/seeg/analysis/wof/metadata/'
               'wof_behavioural_data_compiled.csv')
WHEELS = '${WOF_SOURCE}/seeg/analysis/wof/scripts/wof_wheels.yaml'
OUTDIR = '${WOF_WORK}/wof_revision/derivatives/r2_11_rl_model_v3'

# Participants are taken from the processed directory rather than hardcoded,
# so the sample tracks the original pipeline. Only those with EEG are included:
# The decision was to keep the sample identical across
# behavioural and neural analyses, so a participant with behaviour but no
# usable recording (P10) is excluded here too.
PROCESSED_DIR = '${WOF_SOURCE}/wof/analysis/subject_specific'


def eeg_subjects():
    out = []
    for d in sorted(os.listdir(PROCESSED_DIR)):
        if not os.path.isdir(os.path.join(PROCESSED_DIR, d)):
            continue
        if glob.glob(os.path.join(PROCESSED_DIR, d, '*',
                                  '*_wof_annotated-raw.fif')):
            out.append(d)
    return out

N_STARTS = 20
RHO_MAX = 3.0        # utility exponent cap; prevents m**rho overflowing
SEED = 42

# name -> which of the 6 parameters are free
# order: alpha, alpha_cf, beta, lambda, rho, kappa
MODELS = {
    'full':    [1, 1, 1, 1, 1, 1],
    'no_cf':   [1, 0, 1, 1, 1, 1],
    'no_pers': [1, 1, 1, 1, 1, 0],
    'minimal': [1, 0, 1, 0, 0, 0],
}
# values used when a parameter is fixed (on the natural scale)
FIXED = {'alpha': 0.0, 'alpha_cf': 0.0, 'beta': 1.0,
         'lambda': 1.0, 'rho': 1.0, 'kappa': 0.0}
PNAMES = ['alpha', 'alpha_cf', 'beta', 'lambda', 'rho', 'kappa']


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
# Wheel probabilities, read from the config rather than hardcoded
# ---------------------------------------------------------------------------

def wheel_probs(wheels):
    """{wheel: (p_risky, m_risky, p_safe, m_safe)} for non-balanced wheels."""
    out = {}
    for name, w in wheels.items():
        p1 = float(w['fraction_color1'])
        m1, m2 = float(w['color1_reward']), float(w['color2_reward'])
        if m1 == m2:
            continue                       # balanced: no risky option
        if m1 > m2:
            out[name] = (p1, m1, 1 - p1, m2)
        else:
            out[name] = (1 - p1, m2, p1, m1)
    return out


def unpack(theta, mask):
    """Unconstrained vector -> natural-scale parameters, respecting the mask."""
    p, k = {}, 0
    for i, nm in enumerate(PNAMES):
        if mask[i]:
            x = theta[k]; k += 1
            if nm in ('alpha', 'alpha_cf'):
                p[nm] = expit(x)
            elif nm == 'rho':
                p[nm] = min(np.exp(x), RHO_MAX)
            elif nm in ('beta', 'lambda'):
                p[nm] = np.exp(x)
            else:
                p[nm] = x
        else:
            p[nm] = FIXED[nm]
    return p


def neg_loglike(theta, arrays, mask):
    choice, r, r_cf, p_ri, m_ri, p_sa, m_sa = arrays
    p = unpack(theta, mask)
    a, a_cf = p['alpha'], p['alpha_cf']
    beta, lam, rho, kap = p['beta'], p['lambda'], p['rho'], p['kappa']

    with np.errstate(over='ignore', invalid='ignore'):
        U_r = p_ri * np.power(m_ri, rho)
        U_s = p_sa * np.power(m_sa, rho)
    if not (np.all(np.isfinite(U_r)) and np.all(np.isfinite(U_s))):
        return 1e10

    Q_r = Q_s = 0.0
    prev = -1
    nll = 0.0
    for t in range(len(choice)):
        V_r = lam * U_r[t] + Q_r + (kap if prev == 1 else 0.0)
        V_s = lam * U_s[t] + Q_s + (kap if prev == 0 else 0.0)
        diff = V_r - V_s
        if not np.isfinite(diff):
            return 1e10
        pr = expit(beta * diff)
        pr = min(max(pr, 1e-9), 1 - 1e-9)
        nll -= np.log(pr) if choice[t] == 1 else np.log(1 - pr)

        if choice[t] == 1:
            Q_r += a * (r[t] - Q_r)
            Q_s += a_cf * (r_cf[t] - Q_s)
        else:
            Q_s += a * (r[t] - Q_s)
            Q_r += a_cf * (r_cf[t] - Q_r)
        prev = choice[t]
    if not np.isfinite(nll):
        return 1e10
    return nll


def fit_model(arrays, mask, n_starts, rng):
    n_free = int(np.sum(mask))
    best = None
    for s in range(n_starts):
        x0 = np.zeros(n_free) if s == 0 else rng.normal(0, 1.0, n_free)
        try:
            res = minimize(neg_loglike, x0, args=(arrays, mask),
                           method='L-BFGS-B')
        except Exception:
            continue
        if res.success or best is None:
            if best is None or res.fun < best.fun:
                best = res
        elif res.fun < best.fun:
            best = res
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n-starts', type=int, default=N_STARTS)
    args = ap.parse_args()

    outdir = _assert_safe_outdir()
    print(f'Reading : {BEHAVIOURAL}')
    print(f'Writing : {outdir}')
    print(f'Multi-start fitting: {args.n_starts} initialisations per model')
    print(f'rho capped at {RHO_MAX} to prevent overflow; other transforms '
          f'unchanged from v1\n')

    with open(WHEELS) as f:
        wheels = yaml.safe_load(f)['wheels']
    wp = wheel_probs(wheels)
    print('Wheel probabilities read from config:')
    for k, v in wp.items():
        print(f'  {k:12s} p_risky={v[0]:.3f} m_risky={v[1]:.0f}  '
              f'p_safe={v[2]:.3f} m_safe={v[3]:.0f}')
    print()

    beh = pd.read_csv(BEHAVIOURAL)
    rng = np.random.default_rng(SEED)
    fits, per_subject_trials = [], {}

    subjects = eeg_subjects()
    print(f'{len(subjects)} participants with EEG: {subjects}\n')
    for subj in subjects:
        sess_all = sorted(beh.loc[beh['subject'] == subj, 'session'].unique())
        d = beh[(beh['subject'] == subj) &
                (beh['session'] == sess_all[0]) &
                (beh['risk'] != 'neutral')].copy()
        d = d[d['wheel'].isin(wp.keys())]
        if len(d) < 20:
            print(f'{subj}: only {len(d)} usable trials, skipped')
            continue

        choice = (d['risk'] == 'high').astype(int).to_numpy()
        r = d['effect'].astype(float).to_numpy()
        r_cf = np.where(d['win_lose'].values == 'loss',
                        d['alternate_amount'].astype(float).values, 0.0)
        p_ri = d['wheel'].map(lambda w: wp[w][0]).to_numpy()
        m_ri = d['wheel'].map(lambda w: wp[w][1]).to_numpy()
        p_sa = d['wheel'].map(lambda w: wp[w][2]).to_numpy()
        m_sa = d['wheel'].map(lambda w: wp[w][3]).to_numpy()
        arrays = (choice, r, r_cf, p_ri, m_ri, p_sa, m_sa)
        per_subject_trials[subj] = len(d)

        row = {'subject': subj, 'n_trials': len(d),
               'prop_risky': float(choice.mean())}
        for mname, mask in MODELS.items():
            res = fit_model(arrays, mask, args.n_starts, rng)
            if res is None:
                print(f'{subj}: {mname} failed to fit')
                continue
            k = int(np.sum(mask))
            nll = float(res.fun)
            row[f'{mname}_nll'] = nll
            row[f'{mname}_k'] = k
            row[f'{mname}_AIC'] = 2 * k + 2 * nll
            row[f'{mname}_BIC'] = k * np.log(len(d)) + 2 * nll
            p = unpack(res.x, mask)
            for nm in PNAMES:
                row[f'{mname}_{nm}'] = p[nm]
        fits.append(row)
        print(f'{subj}: {len(d)} trials, '
              f'{choice.mean()*100:.0f}% risky | '
              + '  '.join(f'{m} BIC={row.get(f"{m}_BIC", np.nan):.1f}'
                          for m in MODELS))

    if not fits:
        sys.exit('No participants fitted.')
    F = pd.DataFrame(fits)
    F.to_csv(_out('rl_fits.csv'), index=False)

    # ---- model comparison ----
    lines = ['R2.11 - reinforcement-learning model with model comparison',
             '=' * 64, '',
             'Model (following the specification in wof_rl_model.py):',
             '  U = p * m^rho ; V = lambda*U + Q + kappa*perseveration',
             '  P(risky) = sigmoid(beta * (V_risky - V_safe))',
             '  chosen:   Q += alpha    * (r    - Q)',
             '  unchosen: Q += alpha_cf * (r_cf - Q)', '',
             f'{len(F)} participants, '
             f'{int(F["n_trials"].sum())} imbalanced trials',
             f'Multi-start fitting, {args.n_starts} initialisations per model',
             'Wheel probabilities taken from wof_wheels.yaml', '']

    bic_cols = [f'{m}_BIC' for m in MODELS if f'{m}_BIC' in F.columns]
    summ = pd.DataFrame({
        'model': [c.replace('_BIC', '') for c in bic_cols],
        'k': [MODELS[c.replace('_BIC', '')].count(1) for c in bic_cols],
        'sum_BIC': [F[c].sum() for c in bic_cols],
        'sum_AIC': [F[c.replace('BIC', 'AIC')].sum() for c in bic_cols],
        'n_best_BIC': [int((F[bic_cols].idxmin(axis=1) == c).sum())
                       for c in bic_cols],
    }).sort_values('sum_BIC')

    print('\n' + '=' * 64)
    print('MODEL COMPARISON (lower BIC is better)')
    print('=' * 64)
    print(summ.to_string(index=False))
    lines += ['MODEL COMPARISON (lower is better)', summ.to_string(index=False),
              '']

    # ---- the decisive test: does the counterfactual term earn its place? ----
    if 'full_BIC' in F.columns and 'no_cf_BIC' in F.columns:
        dbic = F['no_cf_BIC'] - F['full_BIC']       # positive favours full
        n_fav = int((dbic > 0).sum())
        try:
            w, p = wilcoxon(dbic)
        except Exception:
            w, p = np.nan, np.nan
        msg = (f'\nCounterfactual learning term (alpha_cf):\n'
               f'  BIC(no_cf) - BIC(full) = {dbic.mean():+.2f} on average '
               f'(positive favours including alpha_cf)\n'
               f'  favours the counterfactual model in {n_fav}/{len(dbic)} '
               f'participants\n'
               f'  Wilcoxon on the per-participant difference: '
               f'W = {w:.0f}, p = {p:.4f}\n'
               f'  fitted alpha_cf: median {F["full_alpha_cf"].median():.3f}, '
               f'range {F["full_alpha_cf"].min():.3f}-'
               f'{F["full_alpha_cf"].max():.3f}\n'
               f'  fitted alpha   : median {F["full_alpha"].median():.3f}, '
               f'range {F["full_alpha"].min():.3f}-'
               f'{F["full_alpha"].max():.3f}')
        print(msg)
        lines.append(msg)

    # ---- figure ----
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4))
    ax = axes[0]
    ax.bar(summ['model'], summ['sum_BIC'] - summ['sum_BIC'].min(),
           color='#4a6fa5')
    ax.set_ylabel('Δ summed BIC (vs best)')
    ax.set_title('Model comparison', fontsize=9.5)
    ax.tick_params(axis='x', rotation=30, labelsize=8)

    ax = axes[1]
    for i, nm in enumerate(['full_alpha', 'full_alpha_cf']):
        if nm in F.columns:
            ax.scatter(np.full(len(F), i) +
                       np.random.uniform(-.06, .06, len(F)),
                       F[nm], s=32, color=['#c1272d', '#0b7fab'][i], zorder=3)
    for _, rr in F.iterrows():
        ax.plot([0, 1], [rr['full_alpha'], rr['full_alpha_cf']],
                color='0.75', lw=0.8, zorder=1)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(['α (obtained)', 'α_cf (foregone)'], fontsize=8)
    ax.set_ylabel('Learning rate')
    ax.set_title('Fitted learning rates', fontsize=9.5)

    ax = axes[2]
    if 'full_BIC' in F.columns:
        dd = (F['no_cf_BIC'] - F['full_BIC']).sort_values()
        ax.barh(range(len(dd)), dd,
                color=['#c1272d' if v > 0 else '#999999' for v in dd])
        ax.axvline(0, color='k', lw=0.8)
        ax.set_yticks([])
        ax.set_xlabel('BIC(no α_cf) − BIC(full)')
        ax.set_title('Per participant\n(positive favours α_cf)', fontsize=9)
    for ax in axes:
        for s_ in ('top', 'right'):
            ax.spines[s_].set_visible(False)
    fig.tight_layout()
    fig.savefig(_out('rl_model_comparison.png'), dpi=300)
    fig.savefig(_out('rl_model_comparison.pdf'))

    summ.to_csv(_out('model_comparison.csv'), index=False)

    lines += ['', 'READING THIS', '-' * 64,
              'The reviewer asks for a learning model before claims about',
              'learning are made. Fitting a model containing alpha_cf is not',
              'sufficient: the question is whether it beats a model without',
              'it. If `full` (or `no_pers`) outperforms `no_cf`, participants',
              'learn from foregone outcomes and the claim is supported. If',
              '`no_cf` wins, the behavioural data do not support learning',
              'from counterfactual outcomes and the Discussion should say so.',
              '',
              'CAVEAT ON POWER AND IDENTIFIABILITY. Excluding balanced wheels',
              'leaves about 60 trials per participant. Parameter recovery on',
              'simulated data at that trial count is poor for beta, lambda and',
              'kappa, so INDIVIDUAL PARAMETER ESTIMATES SHOULD NOT BE REPORTED',
              'AS MEASUREMENTS. The model comparison is the robust part, since',
              'it only asks which model predicts choices better. A win for the',
              'simpler model is a verdict about parsimony on limited data, not',
              'proof that participants ignore foregone outcomes.']

    with open(_out('summary.txt'), 'w') as f:
        f.write('\n'.join(lines))
    print('\n' + '\n'.join(lines[-9:]))
    print(f'\nWritten to {outdir}')


if __name__ == '__main__':
    main()
