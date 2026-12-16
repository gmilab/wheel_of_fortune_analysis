"""Session trend in high-risk choice, specified properly:
all imbalanced trials, wheel type as a covariate, participant random intercept.
"""
import os
import numpy as np, pandas as pd
from pymer4.models import Lmer

ROOT = '${WOF_WORK}/'
D = ROOT + 'wof_revision/derivatives/'
for src in (D + 'trial_table/trial_table.csv', D + 'risk_ev/risk_ev_trials.csv',
            D + 'risk_ev/risk_ev_trials_v2.csv'):
    if os.path.exists(src):
        d = pd.read_csv(src)
        if 'risky' in d.columns and 'trial_index' in d.columns:
            print('using %s  (%d rows)' % (src, len(d)))
            break
d['pid'] = d['participant_id'].astype(str) if 'participant_id' in d else d['pid'].astype(str)
d['trial_z'] = (d.trial_index - d.trial_index.mean()) / d.trial_index.std()
W = next((c for c in ['highly_imbalanced','wheel','wheel_type','steep'] if c in d.columns), None)
print('wheel covariate: %s   trials: %d   participants: %d\n' % (W, len(d), d.pid.nunique()))

for lab, f in [('without wheel', 'risky ~ trial_z + (1|pid)'),
               ('with wheel',    'risky ~ trial_z + %s + (1|pid)' % W)]:
    m = Lmer(f, data=d, family='binomial'); m.fit(summarize=False)
    r = m.coefs.loc['trial_z']
    b, lo, hi, p = r['Estimate'], r['2.5_ci'], r['97.5_ci'], r['P-val']
    print('%-14s OR = %.3f  (%.3f to %.3f)  p = %.4g   [%s]'
          % (lab, np.exp(b), np.exp(lo), np.exp(hi), p, f))
