"""Does the response scale with the amount missed WITHIN a choice type?

Amount missed is determined by which option was chosen: 15 and 30 arise only
from risky choices, 60 and 100 only from safe ones. This asks whether any
gradient remains once choice type is accounted for.
Read-only except for its own output directory.
"""
import os, sys, io, contextlib
import pandas as pd, numpy as np
from pymer4.models import Lmer

ROOT = '${WOF_WORK}'
B = os.path.join(ROOT, 'wof_revision/derivatives')
OUT = os.path.join(B, 'foregone_within_choice')
if not os.path.realpath(OUT).startswith(ROOT + os.sep):
    sys.exit('refusing to write outside ' + ROOT)
os.makedirs(OUT, exist_ok=True)
WIN = (-0.2, 0.2)

acc = []
for ch in pd.read_csv(os.path.join(B, 'r2_2_lmer_v2', 'envelopes.csv'),
                      chunksize=2_000_000):
    ch = ch[ch.condition.isin(['low_lose', 'high_lose'])
            & ch.time.between(*WIN)]
    if len(ch):
        acc.append(ch.groupby(['subject', 'session', 'trial',
                               'condition'])['envelope'].agg(['sum', 'count']))
T = pd.concat(acc).groupby(level=[0, 1, 2, 3]).sum()
T['env'] = T['sum'] / T['count']
T = T.reset_index()
tt = pd.read_csv(os.path.join(B, 'trial_table', 'trial_table.csv'))
T = T.merge(tt[['subject', 'session', 'trial', 'reward_foregone']],
            on=['subject', 'session', 'trial'], how='inner')
T['amount_z'] = (T.reward_foregone - T.reward_foregone.mean()) / \
                T.reward_foregone.std()
T['safe_choice'] = (T.condition == 'low_lose').astype(float)
print('loss trials %d, participants %d' % (len(T), T.subject.nunique()))
print(T.groupby(['condition', 'reward_foregone']).size().to_string())


def fit(df, formula, label):
    with contextlib.redirect_stdout(io.StringIO()):
        m = Lmer(formula, data=df)
        m.fit(summarize=False)
    c = m.coefs
    print('\n%s   (%d trials, %d participants)'
          % (label, len(df), df.subject.nunique()))
    print(c[['Estimate', '2.5_ci', '97.5_ci', 'T-stat', 'P-val']].to_string())
    return c


a = fit(T, 'env ~ amount_z + (1|subject)', '1. amount alone, all losses')
b = fit(T, 'env ~ amount_z + safe_choice + (1|subject)',
        '2. amount with choice type in the model')
for cond, lab in [('low_lose', '3. within safe choices (missed 60 vs 100)'),
                  ('high_lose', '4. within risky choices (missed 15 vs 30)')]:
    d = T[T.condition == cond]
    fit(d, 'env ~ amount_z + (1|subject)', lab)

pd.concat({'amount_alone': a, 'amount_plus_choice': b}).to_csv(
    os.path.join(OUT, 'within_choice.csv'))
print('\nwrote %s/within_choice.csv' % OUT)
print('\nIf amount_z survives in model 2 and in models 3 and 4, the graded '
      'claim stands. If it only holds in model 1, the gradient is the '
      'choice-type difference restated.')
