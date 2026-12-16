import os
import numpy as np, pandas as pd

D = '${WOF_WORK}/wof_revision/derivatives'
cnt = pd.read_csv(os.path.join(D, 'region_counts.csv'))[['region', 'n_subjects', 'n_contacts']]
WATCH = ['Caudate_L', 'N_Acc_L', 'VS (manual)', 'Frontal_Sup_2_L',
         'Supp_Motor_Area_L', 'Frontal_Inf_Oper_L', 'Precentral_L']

for c, asc in (('high_spinner_low_spinner', False), ('low_win_lose', True)):
    w = pd.read_csv(os.path.join(D, 'nmf_summary',
                                 'window_effect_by_region_%s.csv' % c))
    m = w.merge(cnt, on='region', how='left')
    cov = m[['n_subjects', 'n_contacts']].copy()
    cov['n_contacts'] = np.log10(cov['n_contacts'].clip(lower=1))
    ok = cov.notna().all(axis=1)
    X = np.column_stack([np.ones(ok.sum()), cov[ok].values])
    y = m.loc[ok, 'mean_t'].values
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    m.loc[ok, 'adj_t'] = y - X @ beta
    m.loc[~ok, 'adj_t'] = m.loc[~ok, 'mean_t']        # VS has no coverage row
    m['adj_rank'] = m['adj_t'].rank(ascending=asc, method='min').astype(int)
    m = m.sort_values('adj_t', ascending=asc)
    print('\n=== %s ===  (coverage-adjusted, %s first)'
          % (c, 'most negative' if asc else 'most positive'))
    print(m[['region', 'mean_t', 'adj_t', 'rank', 'adj_rank',
             'n_contacts']].head(10)
          .to_string(index=False, float_format=lambda x: '%+.3f' % x))
    print('  watch list:')
    print(m[m.region.isin(WATCH)][['region', 'mean_t', 'adj_t', 'rank',
                                   'adj_rank', 'n_contacts']]
          .to_string(index=False, float_format=lambda x: '%+.3f' % x))
    m.to_csv(os.path.join(D, 'nmf_summary',
                          'coverage_adjusted_%s.csv' % c), index=False)
