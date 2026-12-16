"""Seed and bootstrap stability of the NMF motifs.

Runs on the saved factorization inputs, so it uses exactly the matrices the
reported solution used. Reference solution: k=3, nndsvda init, KL loss, mu
solver, random_state=0, i.e. the one in the manuscript.

Seeds:     refit with random initialisation, N_SEEDS times.
Bootstrap: resample regions with replacement, N_BOOT times, always retaining
           the VS row once, since its presence is not a sampling question.

Motifs are matched to the reference by Hungarian assignment on the
correlation between motif maps (rows of H).
"""
import os, sys
import numpy as np, pandas as pd
from sklearn.decomposition import NMF
from scipy.optimize import linear_sum_assignment
from joblib import Parallel, delayed

import sys as _sys
D = _sys.argv[1] if len(_sys.argv) > 1 else \
    '${WOF_WORK}/wof_revision/derivatives/nmf_rerun_Oct2026'
OUT = _sys.argv[2] if len(_sys.argv) > 2 else \
    '${WOF_WORK}/wof_revision/derivatives/nmf_stability'
print('[stability] input', D)
print('[stability] output', OUT)
K = 3
N_SEEDS = 20
N_BOOT = 100
N_JOBS = 8
os.makedirs(OUT, exist_ok=True)


def fit(X, k=K, init='nndsvda', seed=0):
    m = NMF(n_components=k, init=init, beta_loss='kullback-leibler',
            solver='mu', max_iter=3000, random_state=seed)
    W = m.fit_transform(X)
    return W, m.components_


def match(H_ref, H):
    C = np.corrcoef(np.vstack([H_ref, H]))[:len(H_ref), len(H_ref):]
    r, c = linear_sum_assignment(-C)
    perm = np.empty(len(H_ref), dtype=int)
    cor = np.empty(len(H_ref))
    for i, j in zip(r, c):
        perm[i] = j
        cor[i] = C[i, j]
    return perm, cor


def one_seed(X, H_ref, W_ref, vs, s):
    W, H = fit(X, init='random', seed=s)
    perm, cor = match(H_ref, H)
    out = dict(seed=s, min_map_r=cor.min(), mean_map_r=cor.mean())
    for i in range(K):
        out['w_r_motif%d' % (i + 1)] = np.corrcoef(
            W_ref[:, i], W[:, perm[i]])[0, 1]
    if vs is not None:
        ref_vs = int(np.argmax(W_ref[vs]))
        out['vs_motif_matches'] = int(np.argmax(W[vs]) == perm[ref_vs])
        out['vs_weight'] = W[vs, perm[ref_vs]]
    return out


def one_boot(X, H_ref, W_ref, vs, b):
    rng = np.random.default_rng(1000 + b)
    others = [i for i in range(X.shape[0]) if i != vs]
    idx = list(rng.choice(others, size=len(others), replace=True))
    if vs is not None:
        idx = idx + [vs]
    Xb = X[idx]
    vs_pos = len(idx) - 1 if vs is not None else None
    W, H = fit(Xb)
    perm, cor = match(H_ref, H)
    out = dict(boot=b, min_map_r=cor.min(), mean_map_r=cor.mean())
    if vs is not None:
        ref_vs = int(np.argmax(W_ref[vs]))
        out['vs_motif_matches'] = int(np.argmax(W[vs_pos]) == perm[ref_vs])
        out['vs_weight'] = W[vs_pos, perm[ref_vs]]
    return out


summary = []
for comp in sorted(os.listdir(D)):
    f = os.path.join(D, comp, 'X_nn.npy')
    if not os.path.exists(f):
        continue
    X = np.load(f)
    names = [n for n in open(os.path.join(D, comp, 'roi_names.txt')
                             ).read().split('\n') if n]
    vs = next((i for i, n in enumerate(names) if n.endswith('VS.csv')), None)
    W_ref, H_ref = fit(X)
    print('\n==== %s   X %s   VS row %s' % (comp, X.shape, vs))
    sys.stdout.flush()

    sd = pd.DataFrame(Parallel(n_jobs=N_JOBS)(
        delayed(one_seed)(X, H_ref, W_ref, vs, s) for s in range(N_SEEDS)))
    bd = pd.DataFrame(Parallel(n_jobs=N_JOBS)(
        delayed(one_boot)(X, H_ref, W_ref, vs, b) for b in range(N_BOOT)))
    sd.to_csv('%s/%s_seeds.csv' % (OUT, comp), index=False)
    bd.to_csv('%s/%s_bootstrap.csv' % (OUT, comp), index=False)

    row = dict(comparison=comp, n_regions=X.shape[0],
               seed_mean_map_r=sd.mean_map_r.mean(),
               seed_min_map_r=sd.min_map_r.min(),
               boot_mean_map_r=bd.mean_map_r.mean(),
               boot_min_map_r=bd.min_map_r.min())
    if vs is not None:
        row.update(seed_vs_match=sd.vs_motif_matches.mean(),
                   boot_vs_match=bd.vs_motif_matches.mean(),
                   boot_vs_weight_median=bd.vs_weight.median(),
                   boot_vs_weight_lo=bd.vs_weight.quantile(0.025),
                   boot_vs_weight_hi=bd.vs_weight.quantile(0.975))
    summary.append(row)
    print('  seeds   mean map r %.3f  worst %.3f  VS motif reproduced %.0f%%'
          % (row['seed_mean_map_r'], row['seed_min_map_r'],
             100 * row.get('seed_vs_match', np.nan)))
    print('  bootstr mean map r %.3f  worst %.3f  VS motif reproduced %.0f%%'
          % (row['boot_mean_map_r'], row['boot_min_map_r'],
             100 * row.get('boot_vs_match', np.nan)))
    sys.stdout.flush()

s = pd.DataFrame(summary)
s.to_csv(OUT + '/stability_summary.csv', index=False)
print('\n===== summary')
print(s.to_string(index=False))
print('\nwrote', OUT)
