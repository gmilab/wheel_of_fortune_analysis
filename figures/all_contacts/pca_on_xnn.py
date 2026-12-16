import os
import numpy as np, pandas as pd
from sklearn.decomposition import PCA

B = '${WOF_WORK}/wof_revision/derivatives'
S = os.path.join(B, 'nmf_summary')
KMAX = int(os.environ.get('KMAX', '6'))
COMPS = ['low_win_lose', 'high_spinner_low_spinner']

rows = []
for comp in COMPS:
    p = os.path.join(B, 'nmf_rerun_Oct2026', comp, 'X_nn.npy')
    X = np.load(p)
    nx2 = np.linalg.norm(X) ** 2
    print('%s  X_nn %s' % (comp, X.shape), flush=True)
    for k in range(1, KMAX + 1):
        m = PCA(n_components=k)
        Xh = m.inverse_transform(m.fit_transform(X))
        frac = 1.0 - (np.linalg.norm(X - Xh) ** 2) / nx2
        rows.append(dict(contrast=comp, k=k, frac_explained=frac))
        print('  k=%d  explained %.4f' % (k, frac), flush=True)

d = pd.DataFrame(rows)
d.to_csv(os.path.join(S, 'pca_on_xnn.csv'), index=False)

nm = pd.read_csv(os.path.join(S, 'nmf_k_sweep.csv'))
print('\ncomparison on the same matrix, same metric')
for comp in COMPS:
    a = nm[nm.contrast == comp].set_index('k').frac_explained
    b = d[d.contrast == comp].set_index('k').frac_explained
    print('===', comp)
    for k in range(1, KMAX + 1):
        if k in a.index and k in b.index:
            print('  k=%d  NMF %.4f  PCA %.4f  gap %+.4f'
                  % (k, a[k], b[k], a[k] - b[k]))
print('\nwrote %s/pca_on_xnn.csv' % S)
