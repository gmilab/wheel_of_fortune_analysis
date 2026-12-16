# Pooled loss versus win on the 1-4 Hz envelope, same measure and window as
# the rest of Figure 2. Checks the source before fitting anything.
# Run with the shared lab environment.
import glob, os
import numpy as np, pandas as pd
from pymer4.models import Lmer

B = '${WOF_WORK}/wof_revision/derivatives'
K = '${WOF_SOURCE}/wof/analysis/striatum_only_revisedSept2026'
OUT = os.path.join(B, 'slow_outcome_envelope')
CELLS = ['low_lose', 'low_win', 'neutral_lose', 'neutral_win',
         'high_lose', 'high_win']
WIN = (-0.2, 0.2)
SRC = os.path.join(B, 'r2_2_lmer_v2', 'envelopes.csv')

assert OUT.startswith('${WOF_WORK}/'), 'refusing to write outside own tree'
os.makedirs(OUT, exist_ok=True)

print('per-subject band folders under the source tree:')
for d in sorted(glob.glob(os.path.join(K, '*', 'subject_specific_epochs'))):
    n = len(glob.glob(os.path.join(d, '*_epochs.csv')))
    print('   %s  (%d files)' % (d, n))

head = pd.read_csv(SRC, nrows=5)
print('\n%s\ncolumns: %s' % (SRC, list(head.columns)))


def pick(cols, *cands):
    for c_ in cands:
        for c in cols:
            if str(c).lower().replace(' ', '') == c_:
                return c
    raise RuntimeError('no column among %s in %s' % (cands, list(cols)))


CT = pick(head.columns, 'time')
CV = pick(head.columns, 'amplitude_envelope_normalized', 'envelope_normalized',
          'envelope', 'amplitude')
CS = pick(head.columns, 'subject')
CE = pick(head.columns, 'epoch_uid', 'epoch', 'trial')
use = [c for c in {CT, CV, CS, CE, 'condition', 'session'} if c in head.columns]

parts = []
for ch in pd.read_csv(SRC, usecols=use, chunksize=2_000_000):
    ch = ch[ch['condition'].isin(CELLS) & (ch[CT] >= WIN[0]) & (ch[CT] <= WIN[1])]
    if len(ch):
        parts.append(ch)
d = pd.concat(parts, ignore_index=True)
print('%d rows in window | value column %s' % (len(d), CV))
print('value range %.4g to %.4g, mean %.4g, sd %.4g'
      % (d[CV].min(), d[CV].max(), d[CV].mean(), d[CV].std()))

if 'session' in d.columns:
    d = d.groupby(CS, group_keys=False).apply(
        lambda g: g[g.session == g.session.min()])

T = (d.groupby([CS, 'condition', CE])[CV].mean().reset_index()
     .rename(columns={CS: 'subject', CV: 'v', CE: 'epoch'}))
T['risk'] = T.condition.str.split('_').str[0]
T['win_lose'] = T.condition.str.split('_').str[1]
print('\n%d trials, %d participants' % (len(T), T.subject.nunique()))
if T.subject.nunique() < 18 or abs(T[['v']].abs().mean().iloc[0]) > 100:
    print('\nSTOP: expected 19 participants and normalised values.'
          ' Check the source before trusting anything below.')

T.to_csv(os.path.join(OUT, 'trial_window_means.csv'), index=False)
lines = []
def say(s):
    print(s)
    lines.append(str(s))

pm = T.groupby(['subject', 'risk', 'win_lose'])['v'].mean().reset_index()
say('participant means by cell')
say(pm.pivot_table(index='risk', columns='win_lose', values='v',
                   aggfunc='mean').round(4).to_string())
say(pm.pivot_table(index='risk', columns='win_lose', values='v',
                   aggfunc='count').to_string())

rows = []
for formula, title in (('v ~ win_lose + (1|subject)', 'VALENCE ALONE'),
                       ('v ~ win_lose + risk + (1|subject)', 'VALENCE PLUS RISK'),
                       ('v ~ win_lose * risk + (1|subject)', 'VALENCE BY RISK')):
    m = Lmer(formula, data=T)
    m.fit(summarize=False)
    co = m.coefs
    E, L, H, P = (pick(co.columns, 'estimate'),
                  pick(co.columns, '2.5_ci', '2.5ci'),
                  pick(co.columns, '97.5_ci', '97.5ci'),
                  pick(co.columns, 'p-val', 'pval', 'p_val'))
    say('')
    say('%s   %s' % (title, formula))
    for name in co.index:
        if str(name) == '(Intercept)':
            continue
        say('  %-32s b = %+.4f  95%% CI %+.4f to %+.4f  p = %.6f'
            % (name, co.loc[name, E], co.loc[name, L], co.loc[name, H],
               co.loc[name, P]))
        rows.append(dict(model=title, term=str(name), estimate=co.loc[name, E],
                         ci_lo=co.loc[name, L], ci_hi=co.loc[name, H],
                         p=co.loc[name, P]))

pd.DataFrame(rows).to_csv(os.path.join(OUT, 'slow_outcome_envelope.csv'),
                          index=False)
with open(os.path.join(OUT, 'summary.txt'), 'w') as fh:
    fh.write('source: %s\n\n' % SRC)
    fh.write('\n'.join(lines) + '\n')
print('\nwrote to %s' % OUT)
