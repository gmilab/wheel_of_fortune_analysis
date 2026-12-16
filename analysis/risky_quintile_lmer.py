"""Session trend in high-risk choice as a mixed model on quintile-level data,
to match the paper's house style. Reports the LMER on proportions and, where
pymer4 accepts it, the binomial GLMER on counts.
"""
import numpy as np, pandas as pd
from pymer4.models import Lmer

SRC = '${WOF_WORK}/wof_revision/derivatives/risk_ev/risk_ev_trials.csv'
d = pd.read_csv(SRC)
d['pid'] = d['participant_id'].astype(str)
d['q'] = pd.qcut(d.trial_index, 5, labels=False, duplicates='drop') + 1

g = d.groupby(['pid', 'q']).risky.agg(n_risky='sum', n='size').reset_index()
g['prop'] = g.n_risky / g.n
g['n_safe'] = g.n - g.n_risky
g['q_z'] = (g.q - g.q.mean()) / g.q.std()
print('%d participant-by-quintile cells, %d participants\n' % (len(g), g.pid.nunique()))

print('=== LMER on per-participant quintile proportions')
m = Lmer('prop ~ q_z + (1|pid)', data=g)
m.fit(summarize=False)
r = m.coefs.loc['q_z']
print('    b = %+.4f per SD of quintile  (95%% CI %+.4f to %+.4f)  p = %.4g\n'
      % (r['Estimate'], r['2.5_ci'], r['97.5_ci'], r['P-val']))

print('=== binomial GLMER on quintile counts')
try:
    m2 = Lmer('cbind(n_risky, n_safe) ~ q_z + (1|pid)', data=g, family='binomial')
    m2.fit(summarize=False)
    r2 = m2.coefs.loc['q_z']
    b, lo, hi, p = r2['Estimate'], r2['2.5_ci'], r2['97.5_ci'], r2['P-val']
    print('    OR = %.3f per SD of quintile  (%.3f to %.3f)  p = %.4g'
          % (np.exp(b), np.exp(lo), np.exp(hi), p))
except Exception as e:
    print('    not available in pymer4: %s' % e)
