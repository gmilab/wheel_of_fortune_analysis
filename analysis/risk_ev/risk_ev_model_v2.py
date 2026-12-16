import pandas as pd
from pymer4.models import Lmer
D = '${WOF_WORK}/wof_revision/derivatives/risk_ev/risk_ev_trials_v2.csv'
d = pd.read_csv(D)
d['pid'] = d.participant_id.astype(str)
print('rows %d | participants %d' % (len(d), d.pid.nunique()))
for f in ['beta_z ~ risk_z + (1|pid)',
          'beta_z ~ ev_z + (1|pid)',
          'beta_z ~ risk_z + ev_z + (1|pid)']:
    print('\n===', f)
    m = Lmer(f, data=d)
    m.fit(summarize=False)
    print(m.coefs.round(6).to_string())
w = d.groupby(['geom', 'risk']).ev_chosen.first().round(2)
print('\nEV per cell (should be ~20/20 and 10.00/13.50):')
print(w.to_string())
