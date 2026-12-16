import os
import pandas as pd

B = '${WOF_WORK}/wof_revision/derivatives'
S = os.path.join(B, 'nmf_summary')

names = pd.read_csv(os.path.join(S, 'TableS1_formatted.csv'))
M = dict(zip(names['Atlas label'], names['Region']))


def pretty(k):
    if k in M:
        return M[k]
    s = k[:-2] if k.endswith('_L') or k.endswith('_R') else k
    return s.replace('_', ' ')


out = []
for comp, tag in (('low_win_lose', 'Outcome'),
                  ('high_spinner_low_spinner', 'Choice')):
    d = pd.read_csv(os.path.join(S, 'window_frac_fdr_%s.csv' % comp))
    d = d[['region', 'mean_t', 'frac_fdr']].copy()
    d['mean_t'] = d['mean_t'].round(2)
    d['frac_fdr'] = (d['frac_fdr'] * 100).round(1)
    d.columns = ['region', '%s mean t' % tag, '%s %% bins FDR' % tag]
    out.append(d.set_index('region'))

t = out[0].join(out[1], how='outer').reset_index()
t['Region'] = t.region.map(pretty)
t = t[['Region', 'Outcome mean t', 'Outcome % bins FDR',
       'Choice mean t', 'Choice % bins FDR']].sort_values('Region')
t.to_csv(os.path.join(S, 'TableWindow_formatted.csv'), index=False)
print(t.to_string(index=False, na_rep='-'))
print('\nrows: %d' % len(t))
unmapped = sorted(set(out[0].index) | set(out[1].index))
unmapped = [r for r in unmapped if r not in M]
if unmapped:
    print('not in the name map:', unmapped)
print('wrote %s/TableWindow_formatted.csv' % S)
