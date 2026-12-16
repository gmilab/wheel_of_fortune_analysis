#!/usr/bin/env python
"""AUC by session quintile: is the fade a loss of signal or of beta's role?

Three curves per quintile.
  wheel only   - does choice still track the experimental design? If this is
                 flat, the data have not degraded.
  beta only    - rank AUC of pre-choice beta predicting the risky choice.
  wheel + beta - logistic fit, reported to match the pooled figure. Fitted and
                 scored within the same quintile, so read it for stability
                 across quintiles rather than as an out-of-sample estimate.

Confidence intervals are bootstrapped over participants, 2000 resamples.
"""
import os
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
matplotlib.rcParams.update({'pdf.fonttype': 42, 'font.size': 10,
                            'axes.spines.top': False,
                            'axes.spines.right': False})

D = ('${WOF_WORK}/wof_revision/derivatives/ddm_bounded_t/'
     'prepared_trials.csv')
OUT = '${WOF_WORK}/wof_revision/derivatives/auc_by_quintile'
NBOOT = 2000
RNG = np.random.default_rng(0)
os.makedirs(OUT, exist_ok=True)

d = pd.read_csv(D)
print('columns:', list(d.columns))

# response is coded -1 for the low-risk option and +1 for the high-risk one
if 'risky' not in d.columns and 'response' in d.columns:
    d['risky'] = (d['response'] == 1).astype(int)
    print('derived risky from response: rate %.3f' % d['risky'].mean())


def pick(cands, what):
    for c in cands:
        if c in d.columns:
            return c
    raise SystemExit('could not find a column for %s among %s' % (what, cands))


CH = pick(['risky', 'chose_high_risk', 'choice_high_risk'], 'choice')
BE = pick(['beta_z', 'beta'], 'beta')
TR = pick(['trial_index', 'trial'], 'trial index')
PI = pick(['pid', 'participant_id', 'subject'], 'participant')
WH = pick(['highly_imbalanced', 'steep', 'wheel_steep', 'is_steep'], 'wheel')
print('using choice=%s beta=%s trial=%s pid=%s wheel=%s'
      % (CH, BE, TR, PI, WH))

d = d.dropna(subset=[CH, BE, TR, PI, WH]).copy()
d['q'] = pd.qcut(d[TR], 5, labels=False, duplicates='drop')
print('%d trials, %d participants, quintile sizes %s'
      % (len(d), d[PI].nunique(), d.groupby('q').size().tolist()))


def auc_single(y, x, flip):
    y = np.asarray(y, int)
    if len(np.unique(y)) < 2:
        return np.nan
    return roc_auc_score(y, -np.asarray(x, float) if flip else np.asarray(x, float))


def auc_joint(sub):
    y = sub[CH].values.astype(int)
    if len(np.unique(y)) < 2 or len(sub) < 20:
        return np.nan
    X = sub[[BE, WH]].values.astype(float)
    m = LogisticRegression(max_iter=1000).fit(X, y)
    return roc_auc_score(y, m.predict_proba(X)[:, 1])


def measures(sub):
    return {'wheel': auc_single(sub[CH], sub[WH], True),
            'beta': auc_single(sub[CH], sub[BE], True),
            'joint': auc_joint(sub)}


rows = []
pids = d[PI].unique()
for q, sub in d.groupby('q'):
    obs = measures(sub)
    boot = {k: [] for k in obs}
    for _ in range(NBOOT):
        take = RNG.choice(pids, size=len(pids), replace=True)
        rs = pd.concat([sub[sub[PI] == p] for p in take], ignore_index=True)
        b = measures(rs)
        for k in boot:
            boot[k].append(b[k])
    for k, v in obs.items():
        arr = np.asarray(boot[k], float)
        arr = arr[np.isfinite(arr)]
        lo, hi = (np.percentile(arr, [2.5, 97.5]) if arr.size
                  else (np.nan, np.nan))
        rows.append({'quintile': int(q) + 1, 'predictor': k, 'auc': v,
                     'lo': lo, 'hi': hi, 'n_trials': len(sub)})
    print('q%d  wheel %.3f  beta %.3f  joint %.3f  (n=%d)'
          % (q + 1, obs['wheel'], obs['beta'], obs['joint'], len(sub)))

r = pd.DataFrame(rows)
r.to_csv(os.path.join(OUT, 'auc_by_quintile.csv'), index=False)

fig, ax = plt.subplots(figsize=(4.2, 3.2))
STYLE = {'wheel': ('#4C72B0', 'o', 'Wheel only'),
         'beta': ('#C44E52', 's', 'Pre-choice beta only'),
         'joint': ('#55A868', '^', 'Wheel and beta')}
for k, (c, mk, lab) in STYLE.items():
    s = r[r.predictor == k].sort_values('quintile')
    ax.plot(s.quintile, s.auc, '-' + mk, color=c, ms=5, lw=1.5, label=lab)
    ax.fill_between(s.quintile, s.lo, s.hi, color=c, alpha=0.15, lw=0)
ax.axhline(0.5, color='0.5', lw=0.8, ls='--')
ax.set_xticks([1, 2, 3, 4, 5])
ax.set_xlabel('Session quintile')
ax.set_ylabel('AUC for predicting the risky choice')
ax.legend(fontsize=8, frameon=False, loc='lower left')
fig.tight_layout()
for e in ('pdf', 'png'):
    fig.savefig(os.path.join(OUT, 'auc_by_quintile.' + e),
                dpi=300 if e == 'png' else None)
print('\nwrote auc_by_quintile.{csv,pdf,png} in', OUT)
