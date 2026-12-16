"""Leave-one-participant-out on the windowed LME, current label cache.

Settles the 1 of 16 against 3 of 16 discrepancy between Supplementary
Figure S1 panel F and the reply to Reviewer 2. The 3 of 16 came from
September files predating the behavioural-label fix.
Writes only under ${WOF_WORK}/.
"""
import os, sys, io, contextlib
import pandas as pd, numpy as np
from pymer4.models import Lmer

ROOT = '${WOF_WORK}'
SRC  = os.path.join(ROOT, 'wof_revision/derivatives/r2_2_lmer_v2/envelopes.csv')
OUT  = os.path.join(ROOT, 'wof_revision/derivatives/s1_loo')
if not os.path.realpath(OUT).startswith(ROOT + os.sep):
    sys.exit('refusing to write outside ' + ROOT)
os.makedirs(OUT, exist_ok=True)

WIN = (-0.2, 0.2)
CONTRASTS = [('low_lose', 'low_win'), ('low_lose', 'high_lose'),
             ('low_lose', 'high_win')]
CELLS = sorted({c for pair in CONTRASTS for c in pair})

acc = []
for ch in pd.read_csv(SRC, chunksize=2_000_000):
    ch = ch[ch.condition.isin(CELLS) & ch.time.between(*WIN)]
    if len(ch):
        acc.append(ch.groupby(['subject', 'condition', 'epoch_uid'])['envelope']
                     .agg(['sum', 'count']))
A = pd.concat(acc).groupby(level=[0, 1, 2]).sum()
A['envelope'] = A['sum'] / A['count']
A = A.reset_index()
print('trial-level rows in window: %d' % len(A))


def fit(df, ref):
    df = df.copy()
    df['condition'] = pd.Categorical(df['condition'],
                                     categories=[ref] + [c for c in
                                                 df.condition.unique()
                                                 if c != ref])
    with contextlib.redirect_stdout(io.StringIO()):
        m = Lmer('envelope ~ condition + (1|subject)', data=df)
        m.fit(summarize=False)
    r = m.coefs
    row = [i for i in r.index if i.startswith('condition')][0]
    return float(r.loc[row, 'Estimate']), float(r.loc[row, 'P-val'])


rows = []
for a, b in CONTRASTS:
    d = A[A.condition.isin([a, b])]
    subs = sorted(set(d[d.condition == a].subject) &
                  set(d[d.condition == b].subject))
    d = d[d.subject.isin(subs)]
    est, p = fit(d, b)
    print('\n%s vs %s: full sample estimate %+.3f, p=%.4f, n=%d'
          % (a, b, est, p, len(subs)))
    hits = 0
    for s in subs:
        e2, p2 = fit(d[d.subject != s], b)
        rows.append(dict(contrast='%s_vs_%s' % (a, b), held_out=s,
                         estimate=e2, p=p2))
        hits += int(p2 < 0.05)
    print('  significant in %d of %d leave-one-out fits' % (hits, len(subs)))

pd.DataFrame(rows).to_csv(os.path.join(OUT, 'loo_windowed.csv'), index=False)
print('\nwrote %s/loo_windowed.csv' % OUT)
