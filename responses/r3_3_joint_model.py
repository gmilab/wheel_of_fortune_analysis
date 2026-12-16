"""R3.3: per-participant EU model, one joint LME, variance decomposition.

The reviewer asks for a single model rather than separate LMEs:
  (1) predictions from a one-parameter EU model fitted per participant
  (2) colour and laterality bias
  (3) trial-dynamics regressors (win-stay, low-risk-lose risk aversion)
then the variance explained by each.

Design facts that constrain this, established by r3_3_diagnostic.py:
  - 50/50 wheels carry no risk choice and are excluded (812 of 2024 trials)
  - two informative choice sets remain, thirds and unbal, so alpha is
    weakly identified; the reviewer anticipates this
  - colour-to-risk is counterbalanced by the -rev wheels, so the bias term
    is NOT confounded with risk (r = 0.006)
  - colour 1 was always shown on the left, so colour and side are one term

Writes only under ${WOF_WORK}/.
"""
import os, sys, io, contextlib
import numpy as np, pandas as pd
from scipy.optimize import minimize
from pymer4.models import Lmer

ROOT = '${WOF_WORK}'
TT   = os.path.join(ROOT, 'wof_revision/derivatives/trial_table/trial_table.csv')
OUT  = os.path.join(ROOT, 'wof_revision/derivatives/r3_3_joint')
if not os.path.realpath(OUT).startswith(ROOT + os.sep):
    sys.exit('refusing to write outside ' + ROOT)
os.makedirs(OUT, exist_ok=True)

d = pd.read_csv(TT)
d = d[d.session == d.groupby('subject').session.transform('min')]
print('all trials %d, participants %d' % (len(d), d.subject.nunique()))

# ---------------------------------------------------------------- 1. setup
# Restrict to the participants with usable ventral striatal recordings, so
# that this analysis matches the sample used throughout the manuscript.
import glob as _glob
_VS = sorted({os.path.basename(f).split('_')[0] for f in _glob.glob(
    '${WOF_SOURCE}/wof/analysis/striatum_only_revisedSept2026/'
    'beta_band/subject_specific_epochs/*_striatum_betaband_epochs.csv')})
_before = d.subject.nunique()
d = d[d.subject.astype(str).isin(_VS)]
print('restricted from %d to %d participants' % (_before, d.subject.nunique()))

risk_wheels = [w for w in d.wheel.unique() if not str(w).startswith('5050')]
d = d[d.wheel.isin(risk_wheels)].copy()
d = d.dropna(subset=['chose_high_risk'])
print('risk-choice trials %d across wheels %s' % (len(d), sorted(risk_wheels)))

hi = d.chose_high_risk == 1
d['risky_prob'] = np.where(hi, d.chosen_prob, d.unchosen_prob)
d['risky_mag']  = np.where(hi, d.chosen_magnitude, d.unchosen_magnitude)
d['safe_prob']  = np.where(hi, d.unchosen_prob, d.chosen_prob)
d['safe_mag']   = np.where(hi, d.unchosen_magnitude, d.chosen_magnitude)

# which colour is the risky option on each wheel, from the data itself
risky_colour = {}
for w, g in d.groupby('wheel'):
    m = g.groupby('selection')['chose_high_risk'].mean()
    cand = [s for s in m.index if m[s] > 0.99]
    risky_colour[w] = cand[0] if len(cand) == 1 else np.nan
print('risky colour per wheel: %s' % risky_colour)
d['risky_is_colour1'] = (d.wheel.map(risky_colour) == 1).astype(float)
print('risky option is colour 1 (left) on %.1f%% of trials'
      % (100 * d.risky_is_colour1.mean()))

# ------------------------------------------------- 2. per-participant EU
def nll(par, pr, mr, ps, ms, y):
    a, tau = par
    eu_r = pr * np.power(mr, a)
    eu_s = ps * np.power(ms, a)
    z = np.clip(tau * (eu_r - eu_s), -30, 30)
    p = 1.0 / (1.0 + np.exp(-z))
    p = np.clip(p, 1e-9, 1 - 1e-9)
    return -np.sum(y * np.log(p) + (1 - y) * np.log(1 - p))

fits, rows = {}, []
for s, g in d.groupby('subject'):
    y = g.chose_high_risk.values.astype(float)
    args = (g.risky_prob.values, g.risky_mag.values,
            g.safe_prob.values, g.safe_mag.values, y)
    best = None
    for a0 in (0.3, 0.7, 1.0, 1.5):
        for t0 in (0.05, 0.2, 1.0):
            r = minimize(nll, [a0, t0], args=args, method='L-BFGS-B',
                         bounds=[(0.05, 3.0), (1e-3, 5.0)])
            if best is None or r.fun < best.fun:
                best = r
    a, tau = best.x
    fits[s] = (a, tau)
    rows.append(dict(subject=s, alpha=a, tau=tau, n_trials=len(g),
                     risky_rate=y.mean(), converged=bool(best.success),
                     identified=bool(0 < y.mean() < 1)))
F = pd.DataFrame(rows)
F.to_csv(os.path.join(OUT, 'eu_fits.csv'), index=False)
ident = F[F.identified]
print('\nEU fits: %d participants, %d with both choices present'
      % (len(F), len(ident)))
print('alpha: median %.3f, range %.3f to %.3f'
      % (ident.alpha.median(), ident.alpha.min(), ident.alpha.max()))
print('alpha < 1 (concave, risk averse) in %d of %d'
      % (int((ident.alpha < 1).sum()), len(ident)))

a_arr = d.subject.map({k: v[0] for k, v in fits.items()}).values
t_arr = d.subject.map({k: v[1] for k, v in fits.items()}).values
eu_r = d.risky_prob.values * np.power(d.risky_mag.values, a_arr)
eu_s = d.safe_prob.values * np.power(d.safe_mag.values, a_arr)
d['eu_pred'] = t_arr * (eu_r - eu_s)
d['eu_pred_z'] = (d.eu_pred - d.eu_pred.mean()) / d.eu_pred.std()
print('eu_pred takes %d distinct values' % d.eu_pred.round(6).nunique())

# -------------------------------------------------- 3. dynamics regressors
d = d.sort_values(['subject', 'session', 'trial'])
g = d.groupby(['subject', 'session'])
d['prev_hi'] = g['chose_high_risk'].shift(1)
d['prev_win'] = g['won'].shift(1)
d['win_stay'] = d['prev_win']
d['prev_lowrisk_loss'] = ((d.prev_hi == 0) & (d.prev_win == 0)).astype(float)
d.loc[d.prev_win.isna(), ['win_stay', 'prev_lowrisk_loss']] = np.nan

M = d.dropna(subset=['eu_pred_z', 'risky_is_colour1', 'win_stay',
                     'prev_lowrisk_loss', 'chose_high_risk']).copy()
print('\nmodel rows %d, participants %d' % (len(M), M.subject.nunique()))

# ---------------------------------------------------------- 4. joint model
TERMS = ['eu_pred_z', 'risky_is_colour1', 'win_stay', 'prev_lowrisk_loss']
NICE = {'eu_pred_z': 'EU model prediction',
        'risky_is_colour1': 'colour / side bias',
        'win_stay': 'win-stay (previous win)',
        'prev_lowrisk_loss': 'after a low-risk loss'}
form = 'chose_high_risk ~ ' + ' + '.join(TERMS) + ' + (1|subject)'
print('\n%s' % form)
with contextlib.redirect_stdout(io.StringIO()):
    mod = Lmer(form, data=M, family='binomial')
    mod.fit(summarize=False)
co = mod.coefs
print(co.to_string())
co.to_csv(os.path.join(OUT, 'joint_model_coefs.csv'))

# ------------------------------------------------ 5. variance decomposition
print('\nvariance decomposition of the linear predictor')
contrib = {}
for t in TERMS:
    b = float(co.loc[t, 'Estimate'])
    contrib[t] = b * M[t].values
# normalise across terms so the shares sum to one: the variance of the sum
# is not the sum of the variances when terms covary, which can push a single
# share above 1
tot = sum(np.var(v) for v in contrib.values())
dec = []
for t in TERMS:
    v = np.var(contrib[t])
    dec.append(dict(term=t, label=NICE[t], beta=float(co.loc[t, 'Estimate']),
                    p=float(co.loc[t, 'P-val']), variance=v,
                    share=v / tot if tot else np.nan))
D = pd.DataFrame(dec).sort_values('share', ascending=False)
print(D[['label', 'beta', 'p', 'share']].to_string(index=False))
D.to_csv(os.path.join(OUT, 'variance_decomposition.csv'), index=False)

print('\ndrop-one comparison')
drops = []
for t in TERMS:
    rest = [x for x in TERMS if x != t]
    f2 = 'chose_high_risk ~ ' + ' + '.join(rest) + ' + (1|subject)'
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            m2 = Lmer(f2, data=M, family='binomial')
            m2.fit(summarize=False)
        drops.append(dict(dropped=NICE[t], AIC_without=float(m2.AIC),
                          AIC_full=float(mod.AIC),
                          dAIC=float(m2.AIC) - float(mod.AIC)))
    except Exception as e:
        drops.append(dict(dropped=NICE[t], AIC_without=np.nan,
                          AIC_full=np.nan, dAIC=np.nan))
        print('  %s: %s' % (NICE[t], e))
DD = pd.DataFrame(drops)
print(DD.to_string(index=False))
DD.to_csv(os.path.join(OUT, 'drop_one.csv'), index=False)
print('\npositive dAIC means the model is worse without that term')
print('\nwrote %s' % OUT)
