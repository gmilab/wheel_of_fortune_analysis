import os, glob
import numpy as np, pandas as pd
from scipy.optimize import linear_sum_assignment

R = '${WOF_WORK}/wof_revision/derivatives/loso'
OUT = '${WOF_WORK}/wof_revision/derivatives/nmf_summary'
CONTRASTS = ['low_win_lose', 'high_spinner_low_spinner']


def load(sub, comp):
    d = os.path.join(R, sub, 'nmf', comp)
    hp = os.path.join(d, 'H_pos.npy')
    if not os.path.exists(hp):
        return None, None
    k = np.load(hp).shape[0]
    H = np.concatenate([np.load(hp).reshape(k, -1),
                        np.load(os.path.join(d, 'H_neg.npy')).reshape(k, -1)], 1)
    w = pd.read_csv(os.path.join(d, 'region_motif_weights_substituted.csv'),
                    index_col=0)
    w.index = [str(i).replace('tfr_lmer_', '').replace('.csv', '') for i in w.index]
    return H, w


rows = []
for comp in CONTRASTS:
    Href, Wref = load('NOHOLDOUT', comp)
    if Href is None:
        print('%s: no reference' % comp); continue
    subs = sorted(os.path.basename(p) for p in glob.glob(R + '/SEEG-*')
                  if os.path.exists(os.path.join(p, 'DONE')))
    print('\n=== %s ===  reference %d motifs, %d holdouts'
          % (comp, Href.shape[0], len(subs)))
    for s in subs:
        H, W = load(s, comp)
        if H is None:
            print('  %s: no factorization' % s); continue
        if H.shape[1] != Href.shape[1]:
            print('  %s: shape %s vs reference %s, skipped'
                  % (s, H.shape, Href.shape)); continue
        C = np.corrcoef(Href, H)[:Href.shape[0], Href.shape[0]:]
        r, c = linear_sum_assignment(-C)
        shared = Wref.index.intersection(W.index)
        for i, j in zip(r, c):
            wr = np.corrcoef(Wref.loc[shared].iloc[:, i],
                             W.loc[shared].iloc[:, j])[0, 1]
            rows.append(dict(contrast=comp, holdout=s, ref_motif=i + 1,
                             matched=j + 1, map_r=C[i, j], weight_r=wr,
                             n_shared=len(shared)))

t = pd.DataFrame(rows)
if len(t):
    t.to_csv(os.path.join(OUT, 'loso_motif_stability.csv'), index=False)
    print('\nmatched motif correlations across holdouts')
    print(t.groupby(['contrast', 'ref_motif'])[['map_r', 'weight_r']]
          .agg(['min', 'median', 'max']).round(3).to_string())
    print('\nshared regions per holdout: %d to %d'
          % (t.n_shared.min(), t.n_shared.max()))
    print('\nholdouts with any map r below 0.8:')
    bad = t[t.map_r < 0.8]
    print(bad.to_string(index=False) if len(bad) else '  none')
    print('\nwrote %s/loso_motif_stability.csv' % OUT)
else:
    print('no comparisons made')
