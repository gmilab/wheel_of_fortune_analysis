#!/usr/bin/env python
"""Per-region subject and contact counts, for reviewer 6."""
import os
import pandas as pd, mne

T = '${WOF_WORK}/wof_revision/derivatives/region_specific_tfrs'
OUT = ('${WOF_WORK}/wof_revision/derivatives/'
       'region_counts.csv')

rows = []
for roi in sorted(os.listdir(T)):
    d = os.path.join(T, roi)
    files = sorted(os.listdir(d))
    subs, chans = [], 0
    for f in files:
        t = mne.time_frequency.read_tfrs(os.path.join(d, f), verbose=False)
        if isinstance(t, list):
            t = t[0]
        n = len(t.ch_names)
        del t
        if n == 0:
            continue
        subs.append(f.split('_')[0])
        chans += n
    rows.append({'region': roi, 'n_subjects': len(subs),
                 'n_contacts': chans,
                 'subjects': ' '.join(sorted(set(subs)))})
    print('%-22s %2d subjects %4d contacts'
          % (roi, len(subs), chans), flush=True)

df = pd.DataFrame(rows).sort_values('n_subjects', ascending=False)
df.to_csv(OUT, index=False)
print('\n%d regions, %d with at least 3 subjects, %d contacts total'
      % (len(df), (df.n_subjects >= 3).sum(), df.n_contacts.sum()))
print('[saved]', OUT)
