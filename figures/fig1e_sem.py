import pandas as pd, glob, os, numpy as np

B = ('${WOF_SOURCE}/wof/analysis/striatum_only_revisedSept2026/'
     'beta_band/subject_specific_epochs/*_striatum_betaband_epochs.csv')
subs = sorted({os.path.basename(f).split('_')[0] for f in glob.glob(B)})
t = pd.read_csv('${WOF_WORK}/wof_revision/derivatives/'
                'trial_table/trial_table.csv')
t = t[t.subject.isin(subs)]
t = t[t.session == t.groupby('subject').session.transform('min')]
t = t.sort_values(['subject', 'session', 'trial'])

c = t[t.risk != 'neutral'].dropna(subset=['prev_won', 'prev_risk_num']).copy()
c['prevchoice'] = c.prev_risk_num.map({0: 'safe', 1: 'risky'})
c['prevout'] = c.prev_won.map({0: 'loss', 1: 'win'})

pp = (c.groupby(['subject', 'prevchoice', 'prevout'])
        .chose_high_risk.mean().reset_index())
g = pp.groupby(['prevchoice', 'prevout']).chose_high_risk.agg(['mean', 'std', 'size'])
g['sem'] = g['std'] / np.sqrt(g['size'])
print(g.round(3).to_string())
