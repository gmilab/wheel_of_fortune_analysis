# Table S6: every search space tested on the outcome-locked time-frequency
# maps of Figure 2B and 2C, so the reported p values can be read against the
# whole grid rather than in isolation.
import os
import numpy as np, pandas as pd

B = '${WOF_WORK}/wof_revision/derivatives'
OUT = os.path.join(B, 'table_s6')
assert OUT.startswith('${WOF_WORK}/'), 'refusing to write outside own tree'
os.makedirs(OUT, exist_ok=True)

DIRN = {'both': 'two-sided', 'positive only': 'increases only'}
FULL = '-0.5 to 1.0 s'
POST = '0 to 1.0 s'
EZ = 'epoch z-score'
BL = 'pre-outcome baseline'
rows = []


def add(norm, method, fsearch, tsearch, direction, cond, stat, p, peak=''):
    rows.append(dict(normalisation=norm, method=method, frequency_search=fsearch,
                     time_search=tsearch, direction=direction, condition=cond,
                     statistic=round(float(stat), 1), p=float(p), peak=peak))


for norm, folder in ((EZ, 'tfr_tfce_by_outcome'), (BL, 'tfr_tfce_by_outcome_base')):
    f = os.path.join(B, folder, 'tfce_by_outcome.csv')
    d = pd.read_csv(f)
    for _, r in d.iterrows():
        fs = '1-40 Hz' if 'whole' in str(r['band']) else '1-4 Hz'
        add(norm, 'TFCE', fs, FULL, DIRN[r['sign']], r['condition'],
            r['obs_tfce'], r['p'])

d = pd.read_csv(os.path.join(B, 'tfce_post_outcome', 'tfce_post_outcome.csv'))
for _, r in d.iterrows():
    norm = EZ if 'epoch' in str(r['maps']) else BL
    add(norm, 'TFCE', '1-40 Hz', POST, DIRN[r['sign']], r['condition'],
        r['obs_tfce'], r['global_p'],
        '%.0f Hz, %+.3f s' % (r['peak_hz'], r['peak_s']))

d = pd.read_csv(os.path.join(B, 'tfce_post_outcome_low', 'tfce_post_outcome_low.csv'))
for _, r in d.iterrows():
    norm = EZ if 'epoch' in str(r['maps']) else BL
    add(norm, 'TFCE', '1-4 Hz', POST, DIRN[r['sign']], r['condition'],
        r['obs_tfce'], r['p'],
        '%.0f Hz, %+.3f s' % (r['peak_hz'], r['peak_s']))

for norm, folder in ((EZ, 'tfr_cluster_by_outcome'), (BL, 'tfr_cluster_by_outcome_base')):
    f = os.path.join(B, folder, 'cluster_results.csv')
    try:
        d = pd.read_csv(f)
        print('%s cluster columns: %s' % (folder, list(d.columns)))
        pc = [c for c in d.columns if c.lower() in ('p', 'pval', 'p_value', 'p_max')]
        sc = [c for c in d.columns if c.lower() in ('size', 'n_cells', 'mass',
                                                    'cluster_size', 'stat')]
        cc = [c for c in d.columns if c.lower() in ('condition', 'cond', 'outcome')]
        if not (pc and cc):
            print('  could not map columns, cluster rows left out')
        else:
            for _, r in d.iterrows():
                lo = [c for c in d.columns if 'fmin' in c.lower() or 'f_lo' in c.lower()]
                hi = [c for c in d.columns if 'fmax' in c.lower() or 'f_hi' in c.lower()]
                pk = ('%.0f to %.0f Hz' % (r[lo[0]], r[hi[0]])) if lo and hi else ''
                add(norm, 'cluster size', '1-40 Hz', FULL, 'two-sided',
                    r[cc[0]], r[sc[0]] if sc else np.nan, r[pc[0]], pk)
    except Exception as e:
        print('%s cluster rows skipped: %s' % (folder, e))

_t = pd.DataFrame(rows)
_t['condition'] = _t['condition'].replace({'loss': 'losses', 'win': 'wins'})
rows = _t[(_t.method != 'cluster size') | (_t.p < 0.2)].to_dict('records')
t = pd.DataFrame(rows).sort_values(
    ['normalisation', 'method', 'frequency_search', 'time_search',
     'condition', 'direction']).reset_index(drop=True)
t['p'] = t['p'].map(lambda v: '%.6f' % v)
t.to_csv(os.path.join(OUT, 'table_s6.csv'), index=False)
t.to_csv(os.path.join(OUT, 'table_s6.tsv'), sep='\t', index=False)
print('\n' + t.to_string(index=False))
print('\n%d rows, %d with p < 0.05'
      % (len(t), int((t['p'].astype(float) < 0.05).sum())))
print('wrote table_s6.csv and table_s6.tsv in %s' % OUT)
