import os
import numpy as np, pandas as pd
from sklearn.decomposition import NMF

B = '${WOF_WORK}/wof_revision/derivatives'
OUT = os.path.join(B, 'nmf_summary')
COMPS = os.environ.get('COMPS',
                       'low_win_lose,high_spinner_low_spinner').split(',')
KMAX = int(os.environ.get('KMAX', '6'))

rows = []
for comp in COMPS:
    p = os.path.join(B, 'nmf_rerun_Oct2026', comp, 'X_nn.npy')
    if not os.path.exists(p):
        print('missing', p); continue
    X = np.load(p)
    nx = np.linalg.norm(X)
    print('%s  X %s' % (comp, X.shape), flush=True)
    for k in range(1, KMAX + 1):
        m = NMF(n_components=k, beta_loss='kullback-leibler', solver='mu',
                init='nndsvda', max_iter=3000, random_state=0)
        W = m.fit_transform(X)
        R = X - W @ m.components_
        frac = 1.0 - (np.linalg.norm(R) ** 2) / (nx ** 2)
        rows.append(dict(contrast=comp, k=k, kl_error=m.reconstruction_err_,
                         frac_explained=frac, n_iter=m.n_iter_))
        print('  k=%d  KL %.1f  explained %.4f  iters %d'
              % (k, m.reconstruction_err_, frac, m.n_iter_), flush=True)

d = pd.DataFrame(rows)
d.to_csv(os.path.join(OUT, 'nmf_k_sweep.csv'), index=False)
print('\n' + d.to_string(index=False))
print('\nwrote %s/nmf_k_sweep.csv' % OUT)
