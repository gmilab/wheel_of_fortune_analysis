import pandas as pd
import os as _os, sys as _sys
_r = _os.path.dirname(_os.path.abspath(__file__))
while not _os.path.exists(_os.path.join(_r, 'config.py')) \
        and _r != _os.path.dirname(_r):
    _r = _os.path.dirname(_r)
_sys.path.insert(0, _r)
from config import NO_VS_RECORDING

TT = '${WOF_WORK}/wof_revision/derivatives/trial_table/trial_table.csv'
DEM = '${WOF_SOURCE}/seeg/metadata/demographics.csv'
d = pd.read_csv(TT)
d = d[d.groupby('subject').session.transform('min') == d.session]
d = d[~d.subject.astype(str).str.contains(NO_VS_RECORDING)]
subs = set(d.subject.astype(str).unique())
print('analysis cohort: %d participants' % len(subs))
dem = pd.read_csv(DEM, usecols=['id', 'sex', 'age_seeg', 'laterality',
                                'adhd', 'intellectual_disability', 'asd'])
dem = dem[dem['id'].astype(str).isin(subs)]
missing = subs - set(dem['id'].astype(str))
print('rows matched: %d   missing from demographics: %s'
      % (len(dem), sorted(missing) if missing else 'none'))
age = pd.to_numeric(dem.age_seeg, errors='coerce').dropna()
print('\nage: mean %.1f  SD %.1f  median %.1f  range %.1f to %.1f  (n=%d)'
      % (age.mean(), age.std(), age.median(), age.min(), age.max(), len(age)))
for col in ['sex', 'laterality', 'adhd', 'intellectual_disability', 'asd']:
    v = dem[col].fillna('missing')
    if col in ('adhd', 'intellectual_disability', 'asd'):
        v = v.replace({1: 'Yes', 1.0: 'Yes', 0: 'No', 0.0: 'No'})
    print('%-26s %s' % (col + ':', v.astype(str).str.lower().value_counts().to_dict()))
