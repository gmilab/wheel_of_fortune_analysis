import os, glob
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
matplotlib.rcParams.update({'pdf.fonttype': 42, 'ps.fonttype': 42,
    'font.family': 'sans-serif',
    'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans']})
import matplotlib.pyplot as plt
from nilearn import plotting
import os as _os, sys as _sys
_r = _os.path.dirname(_os.path.abspath(__file__))
while not _os.path.exists(_os.path.join(_r, 'config.py')) \
        and _r != _os.path.dirname(_r):
    _r = _os.path.dirname(_r)
_sys.path.insert(0, _r)
from config import SUBJECTS


L = '${WOF_SOURCE}/seeg/labels'
OUT = '${WOF_WORK}/wof_revision/derivatives/nmf_summary'


rows, missing = [], []
for s in SUBJECTS:
    f = os.path.join(L, '%s.labels.csv' % s)
    if not os.path.exists(f):
        missing.append(s + ' (no file)'); continue
    d = pd.read_csv(f)
    if 'mni_x' not in d.columns:
        missing.append(s + ' (no coordinates)'); continue
    d = d[d[['mni_x', 'mni_y', 'mni_z']].notna().all(axis=1)]
    if 'Type' in d.columns:
        d = d[d.Type.astype(str).str.upper().str.contains('SEEG', na=False)]
    for _, r in d.iterrows():
        rows.append((s, float(r.mni_x), float(r.mni_y), float(r.mni_z)))

c = pd.DataFrame(rows, columns=['subject', 'x', 'y', 'z'])
c.to_csv(os.path.join(OUT, 'contact_coordinates.csv'), index=False)
print('%d contacts from %d participants' % (len(c), c.subject.nunique()))
print('excluded:', missing if missing else 'none')
print('left hemisphere %d, right hemisphere %d'
      % (int((c.x < 0).sum()), int((c.x > 0).sum())))

coords = c[['x', 'y', 'z']].values
fig = plt.figure(figsize=(float(os.environ.get('COV_W','4.2')), 3.4))
disp = plotting.plot_glass_brain(None, display_mode=os.environ.get('COV_VIEW','z'), figure=fig,
                                 annotate=False)
disp.add_markers(coords, marker_color='#B4472E', marker_size=5, alpha=0.65)
fig.suptitle('%d electrode contacts from %d participants, shown in MNI space'
             % (len(c), c.subject.nunique()), fontsize=10, x=0.01, ha='left')
for e in ('pdf', 'png', 'svg'):
    fig.savefig('%s/Figure4A_coverage.%s' % (OUT, e), dpi=400,
                bbox_inches='tight')
print('wrote %s/Figure4A_coverage.pdf' % OUT)
