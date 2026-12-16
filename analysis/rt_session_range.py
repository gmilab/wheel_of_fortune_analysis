#!/usr/bin/env python
"""Peak and trough of the rolling-mean reaction time across the session,
so the Results and the Figure 1E legend can quote the same numbers."""
import os, glob
import numpy as np, pandas as pd

B = '${WOF_WORK}/wof_revision/derivatives'
d = pd.read_csv(os.path.join(B, 'trial_table', 'trial_table.csv'))
d = d[d.session == d.groupby('subject').session.transform('min')]
d['wtype'] = np.where(d.wheel.astype(str).str.startswith('5050'), 'balanced',
             np.where(d.wheel.astype(str).str.startswith('thirds'),
                      'mild', 'steep'))
VS = sorted({os.path.basename(f).split('_')[0] for f in glob.glob(
    '${WOF_SOURCE}/wof/analysis/striatum_only_revisedSept2026/'
    'beta_band/subject_specific_epochs/*_striatum_betaband_epochs.csv')})
d = d[d.subject.astype(str).isin(VS)]

for name, sub in [('imbalanced only', d[d.wtype != 'balanced']),
                  ('all trial types', d)]:
    rt = sub.pivot_table(index='trial', columns='subject',
                         values='decision_time').sort_index()
    m = rt.mean(1).rolling(9, center=True, min_periods=9).mean()
    print('\n%s  (%d trials)' % (name, len(sub)))
    print('  rolling mean peak   %.3f s at trial %d' % (m.max(), m.idxmax()))
    print('  rolling mean trough %.3f s at trial %d' % (m.min(), m.idxmin()))
    print('  peak minus trough   %.0f ms' % (1000 * (m.max() - m.min())))
    print('  first ten trials    %.3f s' % rt.loc[rt.index <= 10].mean(1).mean())
    print('  last ten trials     %.3f s' % rt.loc[rt.index > 90].mean(1).mean())
