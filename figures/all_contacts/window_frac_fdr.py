import os
import numpy as np, pandas as pd
from statsmodels.stats.multitest import multipletests

B = '${WOF_WORK}/wof_revision/derivatives'
WIN = {'low_win_lose': ((1, 4), (-0.05, 0.2)),
       'high_spinner_low_spinner': ((19, 25), (-0.12, 0.0))}
WATCH = ['N_Acc_L', 'Caudate_L', 'Putamen_L', 'Frontal_Sup_2_L',
         'Precentral_L', 'Temporal_Inf_L']

for comp, ((f0, f1), (t0, t1)) in WIN.items():
    print('===', comp, '%g-%g Hz, %g to %g s' % (f0, f1, t0, t1))
    d = os.path.join(B, 'region_specific_tfr_lmers', comp)
    rows = []
    for fn in sorted(os.listdir(d)):
        roi = fn.replace('tfr_lmer_', '').replace('.csv', '')
        m = pd.read_csv(os.path.join(d, fn))
        m = m[(m.freq >= f0) & (m.freq <= f1) &
              (m.time >= t0) & (m.time <= t1)]
        if not len(m):
            continue
        rej = multipletests(m.pval.values, method='fdr_bh')[0]
        rows.append(dict(region=roi, n_bins=len(m), mean_t=m.tstat.mean(),
                         frac_p05_uncorr=(m.pval < 0.05).mean(),
                         frac_fdr=rej.mean()))
    r = pd.DataFrame(rows).sort_values('frac_fdr', ascending=False)
    r.to_csv(os.path.join(B, 'nmf_summary',
                          'window_frac_fdr_%s.csv' % comp), index=False)
    print(r[r.region.isin(WATCH)].to_string(index=False))
    print('top 5 by FDR fraction:')
    print(r.head(5).to_string(index=False))
