import numpy as np, pandas as pd
from scipy.stats import pearsonr
import statsmodels.formula.api as smf

T = ('${WOF_WORK}/wof_revision/derivatives/ddm_bounded_t/'
     'prepared_trials.csv')
B = ('${WOF_SOURCE}/seeg/analysis/wof/metadata/'
     'wof_behavioural_data_compiled.csv')
OUT = '${WOF_WORK}/wof_revision/derivatives/risk_ev'

d = pd.read_csv(T)
b = pd.read_csv(B)
keep = ['subject', 'session', 'trial', 'ev_chosen', 'ev_alternate',
        'selected_amount', 'alternate_amount', 'win_lose']
d = d.merge(b[keep], on=['subject', 'session', 'trial'], how='left',
            suffixes=('', '_b'))
print('merged %d trials, ev_chosen missing %d'
      % (len(d), d.ev_chosen.isna().sum()))
d = d.dropna(subset=['ev_chosen']).copy()
d['risky'] = (d.risk == 'high').astype(int)
d['geom'] = d.wheel.str.replace('-rev', '', regex=False)

print('\n--- design values from the behavioural file')
print(d.groupby(['geom', 'risk']).agg(
    n=('ev_chosen', 'size'),
    ev_chosen=('ev_chosen', lambda s: round(s.iloc[0], 2)),
    ev_alt=('ev_alternate', lambda s: round(s.iloc[0], 2)),
    amount=('selected_amount', lambda s: s.iloc[0]),
    implied_p=('ev_chosen', lambda s: np.nan)).to_string())
chk = d.groupby(['geom', 'risk']).apply(
    lambda g: (g.ev_chosen / g.selected_amount).round(4).unique())
print('\nimplied p(win) per cell:'); print(chk.to_string())

def rep(label, x, y):
    r, p = pearsonr(x, y)
    deg = r ** 2 > 0.999999
    vif = 'inf (collinear)' if deg else '%.2f' % (1 / (1 - r ** 2))
    print('  %-34s r=%+.3f  p=%.2e  n=%d  R2=%.3f  VIF=%s'
          % (label, r, p, len(x), r ** 2, vif))

print('\n--- SELECTED OPTION, all trials')
rep('binary risk vs EV', d.risky, d.ev_chosen)
rep('signed risk_numeric vs EV', d.risk_numeric, d.ev_chosen)

sub = d[d.highly_imbalanced == 1]
print('\n--- SELECTED OPTION, highly imbalanced only (n=%d)' % len(sub))
rep('binary risk vs EV', sub.risky, sub.ev_chosen)

print('\n--- within participant (binary risk vs EV)')
rs = np.array([pearsonr(g.risky, g.ev_chosen)[0]
               for _, g in d.groupby('participant_id')
               if g.risky.nunique() > 1 and g.ev_chosen.nunique() > 1])
print('  n=%d participants  median r=%+.3f  range %+.3f to %+.3f'
      % (len(rs), np.median(rs), rs.min(), rs.max()))

print('\n--- DESIGN LEVEL, both options on every trial')
od = pd.concat([
    pd.DataFrame({'risky': d.risky.values, 'ev': d.ev_chosen.values}),
    pd.DataFrame({'risky': 1 - d.risky.values, 'ev': d.ev_alternate.values})])
rep('binary risk vs EV', od.risky, od.ev)

z = lambda v: (v - v.mean()) / v.std()
d['risk_z'], d['ev_z'] = z(d.risky.astype(float)), z(d.ev_chosen)
d.to_csv(OUT + '/risk_ev_trials_v2.csv', index=False)

print('\n--- beta_z ~ risk + EV, participant cluster-robust OLS')
for f in ['beta_z ~ risk_z', 'beta_z ~ ev_z', 'beta_z ~ risk_z + ev_z']:
    m = smf.ols(f, d).fit(cov_type='cluster',
                          cov_kwds={'groups': d.participant_id})
    print('\n  %s   (AIC %.2f)' % (f, m.aic))
    for n in m.params.index:
        if n == 'Intercept':
            continue
        lo, hi = m.conf_int().loc[n]
        print('    %-8s b=%+.4f [%+.4f, %+.4f]  p=%.4f'
              % (n, m.params[n], lo, hi, m.pvalues[n]))
