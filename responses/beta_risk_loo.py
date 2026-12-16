# Leave-one-participant-out check on the post-outcome beta risk contrast in
# the 0.2 to 0.6 s window, matching the stability check in Supplementary
# Figure S1F. Run with the shared lab environment.
import ast, glob, os
import numpy as np, pandas as pd
from pymer4.models import Lmer

ROOT = '${WOF_WORK}'
B = os.path.join(ROOT, 'wof_revision', 'derivatives')
PBC = os.path.join(ROOT, 'wof_revision', 'scripts', 'plot_beta_choice.py')
OUT = os.path.join(B, 'beta_risk_loo')
CELLS = ['low_lose', 'low_win', 'neutral_lose', 'neutral_win',
         'high_lose', 'high_win']
WIN = (0.2, 0.6)

assert OUT.startswith('${WOF_WORK}/'), 'refusing to write outside own tree'
os.makedirs(OUT, exist_ok=True)


def _consts(path):
    out = {}
    for node in ast.parse(open(path).read()).body:
        if (isinstance(node, ast.Assign) and len(node.targets) == 1
                and isinstance(node.targets[0], ast.Name)):
            try:
                out[node.targets[0].id] = ast.literal_eval(node.value)
            except Exception:
                pass
    return out


def pick(cols, *cands):
    for cand in cands:
        for c in cols:
            if str(c).lower().replace(' ', '') == cand:
                return c
    raise RuntimeError('no column among %s in %s' % (cands, list(cols)))


beta_dir = _consts(PBC)['BETA_DIR']
frames = []
for f in sorted(glob.glob(os.path.join(beta_dir, '*_striatum_betaband_epochs.csv'))):
    d = pd.read_csv(f)
    d = d[(d.session == d.session.min()) & (d.condition.isin(CELLS))
          & (d.time >= WIN[0]) & (d.time <= WIN[1])]
    if len(d):
        frames.append(d.groupby(['subject', 'condition', 'epoch'])
                      ['amplitude_envelope_normalized'].mean().reset_index())
T = pd.concat(frames, ignore_index=True).rename(
    columns={'amplitude_envelope_normalized': 'v'})
T['risk'] = T.condition.str.split('_').str[0]
T['win_lose'] = T.condition.str.split('_').str[1]


def fit(df):
    m = Lmer('v ~ win_lose + risk + (1|subject)', data=df)
    m.fit(summarize=False)
    co = m.coefs
    E = pick(co.columns, 'estimate')
    L = pick(co.columns, '2.5_ci', '2.5ci')
    H = pick(co.columns, '97.5_ci', '97.5ci')
    P = pick(co.columns, 'p-val', 'pval', 'p_val')
    return (float(co.loc['risklow', E]), float(co.loc['risklow', L]),
            float(co.loc['risklow', H]), float(co.loc['risklow', P]))

b, lo, hi, p = fit(T)
print('full sample: %+.4f  95%% CI %+.4f to %+.4f  p = %.6f  n = %d'
      % (b, lo, hi, p, T.subject.nunique()))

rows = [dict(dropped='none', estimate=b, ci_lo=lo, ci_hi=hi, p=p,
             n=T.subject.nunique())]
for s in sorted(T.subject.unique()):
    sub = T[T.subject != s]
    try:
        b, lo, hi, p = fit(sub)
        rows.append(dict(dropped=s, estimate=b, ci_lo=lo, ci_hi=hi, p=p,
                         n=sub.subject.nunique()))
        print('  without %-12s %+.4f  p = %.6f' % (s, b, p))
    except Exception as e:
        print('  without %-12s failed: %s' % (s, e))

res = pd.DataFrame(rows)
res.to_csv(os.path.join(OUT, 'beta_risk_loo.csv'), index=False)
L = res[res.dropped != 'none']
print('\n%d of %d leave-one-out fits reach p < 0.05'
      % (int((L.p < 0.05).sum()), len(L)))
print('estimate range %+.4f to %+.4f' % (L.estimate.min(), L.estimate.max()))
with open(os.path.join(OUT, 'summary.txt'), 'w') as fh:
    fh.write('Leave-one-participant-out, v ~ win_lose + risk + (1|subject),'
             ' window %.2f to %.2f s, reference level high-risk\n\n' % WIN)
    fh.write(res.to_string(index=False) + '\n')
print('wrote beta_risk_loo.csv and summary.txt in %s' % OUT)
