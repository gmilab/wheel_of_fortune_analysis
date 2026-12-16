# Merge the cluster-size grid and the threshold-free grid into one table body.
import os
import pandas as pd

B = '${WOF_WORK}/wof_revision/derivatives'
G = os.path.join(B, 'fig3a_grid_v2', 'band_window_grid.csv')
T = os.path.join(B, 'tfce_fig3a_v2', 'tfce_windows.csv')
OUT = os.path.join(B, 'table_s4')
assert OUT.startswith('${WOF_WORK}/')
os.makedirs(OUT, exist_ok=True)

CNICE = {'high_spinner vs low_spinner':
         'High-risk versus low-risk selection (choice-locked)',
         'low_lose vs low_win':
         'Low-risk loss versus low-risk win (outcome-locked)',
         'low_lose vs high_lose':
         'Low-risk loss versus high-risk loss (outcome-locked)'}
WNICE = {'full epoch +/-1.5': '-1.5 to 1.5 s',
         'plot window -0.5 to 1': '-0.5 to 1.0 s',
         'peri-decision -0.5 to 0.5': '-0.5 to 0.5 s',
         'leave-one-out -0.12 to 0': '-0.12 to 0 s (leave-one-out)'}
BNICE = {'whole plane 1-40': '1-40 Hz (whole plane)', 'beta 13-30': '13-30 Hz',
         'beta 15-30': '15-30 Hz', 'beta 19-25': '19-25 Hz'}
CORD = list(CNICE.values())
WORD = list(WNICE.values())
BORD = list(BNICE.values())
MORD = ['cluster size, two-sided', 'threshold-free, low > high']

rows = []
for _, r in pd.read_csv(G).iterrows():
    rows.append(dict(contrast=CNICE.get(r.contrast, r.contrast),
                     window=WNICE.get(r.window, r.window),
                     band=BNICE.get(r.band, r.band),
                     method=MORD[0], p='%.3f' % float(r.p),
                     extent='%.3f to %.3f (%d cells)' % (r.t0, r.t1, r['size']),
                     freq='%g-%g' % (r.f0, r.f1),
                     peak='%.2f' % float(r.peak)))
for _, r in pd.read_csv(T).iterrows():
    parts = str(r['mask']).split(', ')
    if len(parts) != 3 or parts[2] != 'low > high':
        continue
    rows.append(dict(contrast=CNICE['high_spinner vs low_spinner'],
                     window=WNICE.get(parts[0], parts[0]),
                     band=BNICE.get(parts[1], parts[1]),
                     method=MORD[1], p='%.3f' % float(r.p),
                     extent='', freq='',
                     peak='%.2f' % float(r.peak_tstat)))

d = pd.DataFrame(rows)
d['_c'] = d.contrast.apply(CORD.index)
d['_m'] = d.method.apply(MORD.index)
d['_w'] = d.window.apply(WORD.index)
d['_b'] = d.band.apply(BORD.index)
d = (d.sort_values(['_c', '_m', '_w', '_b'])
      .drop(columns=['_c', '_m', '_w', '_b'])
      .rename(columns={'contrast': 'Contrast', 'window': 'Epoch window',
                       'band': 'Band', 'method': 'Method', 'p': 'p',
                       'extent': 'Cluster extent (s)',
                       'freq': 'Frequency (Hz)', 'peak': 'Peak t'}))
d.to_csv(os.path.join(OUT, 'table_s4.csv'), index=False)
d.to_csv(os.path.join(OUT, 'table_s4.tsv'), index=False, sep='\t')
print(d.to_string(index=False))
print('\n%d rows, significant at 0.05: %d' % (len(d), (d.p.astype(float) < 0.05).sum()))
print('wrote table_s4.csv and table_s4.tsv in %s' % OUT)
