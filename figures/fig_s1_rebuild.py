"""Supplementary Figure S1, rebuilt on the current sample.

Replots from derivatives/r2_2_lmer_v2/envelopes.csv, which is the 1-4 Hz
envelope cache written by r2_2_lmer_contrasts_v2.py with
USE_BEHAVIOURAL_LABELS = True. Condition labels therefore come from the
behavioural record, not the trigger stream, which matters because P03 and
P09 triggers mislabel 80 of 1225 outcome trials.

A-C  envelope by outcome, one panel per risk level
D    participant means in the -0.2 to 0.2 s window, all six cells
E    low-risk loss vs high-risk win, the contrast R2 point 2 asked for
F    leave-one-participant-out stability

Writes only under ${WOF_WORK}/.
"""
import os, sys
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy import stats

ROOT = '${WOF_WORK}'
B    = os.path.join(ROOT, 'wof_revision', 'derivatives')
SRC  = os.path.join(B, 'r2_2_lmer_v2', 'envelopes.csv')
OUT  = os.path.join(B, 'fig_s1')
if not os.path.realpath(OUT).startswith(ROOT + os.sep):
    sys.exit('refusing to write outside ' + ROOT)
os.makedirs(OUT, exist_ok=True)

WIN   = (-0.2, 0.2)
TLIM  = (-0.5, 1.0)
CELLS = ['low_win', 'low_lose', 'neutral_win', 'neutral_lose',
         'high_win', 'high_lose']

head = pd.read_csv(SRC, nrows=0)
print('columns in envelopes.csv: %s' % list(head.columns))

def pick(cands, label):
    for c in cands:
        for col in head.columns:
            if col.lower() == c:
                return col
    sys.exit('cannot find a %s column among %s' % (label, list(head.columns)))

CS = pick(['subject', 'subj', 'participant', 'participant_id'], 'subject')
CC = pick(['condition', 'cond', 'cell'], 'condition')
CT = pick(['time', 'times', 't'], 'time')
CV = pick(['amplitude_envelope_normalized', 'amplitude_envelope',
           'envelope', 'value', 'amplitude'], 'value')
print('using %s / %s / %s / %s' % (CS, CC, CT, CV))

# -------------------------------------------------- chunked aggregation
acc = []
rows_seen = 0
for chunk in pd.read_csv(SRC, usecols=[CS, CC, CT, CV], chunksize=2_000_000):
    rows_seen += len(chunk)
    acc.append(chunk.groupby([CS, CC, CT])[CV].agg(['sum', 'count']))
    print('  %d rows' % rows_seen, end='\r')
A = pd.concat(acc).groupby(level=[0, 1, 2]).sum()
A['mean'] = A['sum'] / A['count']
A = A.reset_index().rename(columns={CS: 'subject', CC: 'condition',
                                    CT: 'time'})
print('\naggregated %d rows -> %d subject/condition/time means'
      % (rows_seen, len(A)))
print('conditions present: %s' % sorted(A['condition'].unique()))
A.to_csv(os.path.join(OUT, 'participant_means_by_time.csv'), index=False)

ntime = A.groupby(['subject', 'condition'])['time'].nunique().max()
trials = (A.groupby('condition')['count'].sum() / ntime).round().astype(int)
print('\napproximate trial counts per cell:')
for c in CELLS:
    if c in trials.index:
        print('  %-13s %4d trials, %2d participants'
              % (c, trials[c], A[A['condition'] == c]['subject'].nunique()))

def tc(cell):
    p = (A[(A['condition'] == cell) & A['time'].between(*TLIM)]
         .pivot_table(index='time', columns='subject', values='mean'))
    return p.index.values, p.mean(1).values, p.sem(1).values, p.shape[1]

def winmean(cell):
    d = A[(A['condition'] == cell) & A['time'].between(*WIN)]
    return d.groupby('subject')['mean'].mean()

def paired(a, b):
    x, y = winmean(a), winmean(b)
    idx = x.index.intersection(y.index)
    d = (x[idx] - y[idx]).values
    t, p = stats.ttest_1samp(d, 0)
    return d, t, p, len(idx), list(idx)

CONTRASTS = [('low_lose', 'low_win',   'low-risk loss\nvs low-risk win'),
             ('low_lose', 'high_lose', 'low-risk loss\nvs high-risk loss'),
             ('low_lose', 'high_win',  'low-risk loss\nvs high-risk win')]

# -------------------------------------------------- figure
COL = {'win': '#2c7fb8', 'lose': '#d7301f'}
fig, ax = plt.subplots(2, 3, figsize=(13.2, 7.6))
ax = ax.ravel()

def missing(a, msg):
    a.axis('off')
    a.text(.5, .5, msg, ha='center', va='center', fontsize=8, color='#b00')

for i, lev in enumerate(['low', 'neutral', 'high']):
    a = ax[i]
    try:
        for oc in ['win', 'lose']:
            t, m, s, n = tc('%s_%s' % (lev, oc))
            a.plot(t, m, color=COL[oc], lw=1.6, label='%s (n=%d)' % (oc, n))
            a.fill_between(t, m - s, m + s, color=COL[oc], alpha=.22, lw=0)
        a.axvspan(*WIN, color='0.85', zorder=0)
        a.axhline(0, color='k', lw=.6)
        a.axvline(0, color='k', lw=.6, ls=':')
        a.set_title('%s  %s-risk outcomes' % ('ABC'[i], lev), fontsize=9.5)
        a.set_xlabel('time from feedback (s)', fontsize=8.5)
        if i == 0:
            a.set_ylabel('1-4 Hz envelope (normalized)', fontsize=8.5)
        a.legend(fontsize=7.5, frameon=False)
    except Exception as e:
        missing(a, 'panel %s failed\n%s' % ('ABC'[i], e))

try:
    a = ax[3]
    rng = np.random.default_rng(0)
    for j, c in enumerate(CELLS):
        v = winmean(c).values
        a.scatter(np.full(len(v), j) + rng.uniform(-.1, .1, len(v)), v,
                  s=12, color=COL[c.split('_')[1]], alpha=.55,
                  edgecolors='none')
        a.plot([j - .24, j + .24], [v.mean()] * 2, color='k', lw=2)
    a.axhline(0, color='k', lw=.6)
    a.set_xticks(range(len(CELLS)))
    a.set_xticklabels([c.replace('_', '\n') for c in CELLS], fontsize=7.5)
    a.set_ylabel('window mean (normalized)', fontsize=8.5)
    a.set_title('D  participant means, %.2f to %.2f s' % WIN, fontsize=9.5)
except Exception as e:
    missing(ax[3], 'panel D failed\n%s' % e)

try:
    a = ax[4]
    for cell, col, lab in [('low_lose', '#d7301f', 'low-risk loss'),
                           ('high_win', '#2c7fb8', 'high-risk win')]:
        t, m, s, n = tc(cell)
        a.plot(t, m, color=col, lw=1.6, label='%s (n=%d)' % (lab, n))
        a.fill_between(t, m - s, m + s, color=col, alpha=.22, lw=0)
    d, tv, p, n, _ = paired('low_lose', 'high_win')
    p = float(pd.read_csv(os.path.join(B, 'r2_2_windowed_balanced', 'windowed_results.csv')).query("window=='primary' and contrast=='low_lose_vs_high_win'")['p'].iloc[0])
    a.axvspan(*WIN, color='0.85', zorder=0)
    a.axhline(0, color='k', lw=.6)
    a.axvline(0, color='k', lw=.6, ls=':')
    a.set_title('E  inconclusive contrast\nn=%d participants, p=%.3f'
                % (n, p), fontsize=9.5)
    a.set_xlabel('time from feedback (s)', fontsize=8.5)
    a.legend(fontsize=7.5, frameon=False)
except Exception as e:
    missing(ax[4], 'panel E failed\n%s' % e)

try:
    a = ax[5]
    L = pd.read_csv(os.path.join(B, 's1_loo', 'loo_windowed.csv'))
    order = ['low_lose_vs_low_win', 'low_lose_vs_high_lose',
             'low_lose_vs_high_win']
    nice = {'low_lose_vs_low_win': 'low-risk loss\nvs low-risk win',
            'low_lose_vs_high_lose': 'low-risk loss\nvs high-risk loss',
            'low_lose_vs_high_win': 'low-risk loss\nvs high-risk win'}
    for k, c in enumerate(order):
        ps = L[L.contrast == c]['p'].values
        rng = np.random.default_rng(k)
        a.scatter(ps, np.full(len(ps), k) + rng.uniform(-.14, .14, len(ps)),
                  s=17, color='#333', alpha=.7, edgecolors='none')
        a.text(1.02, k, '%d/%d' % (int((ps < .05).sum()), len(ps)),
               transform=a.get_yaxis_transform(), va='center', fontsize=8)
        print('  %-34s %d of %d' % (c, int((ps < .05).sum()), len(ps)))
    a.axvline(.05, color='#d7301f', ls='--', lw=1)
    a.set_xscale('log')
    a.set_yticks(range(len(order)))
    a.set_yticklabels([nice[c] for c in order], fontsize=7.5)
    a.set_xlabel('p with each participant held out', fontsize=8.5)
    a.set_title('F  leave-one-participant-out stability', fontsize=9.5)
except Exception as e:
    missing(ax[5], 'panel F failed\n%s' % e)

fig.suptitle('Supplementary Figure S1. Ventral striatal low-frequency '
             'responses to feedback are strongest following low-risk losses.',
             fontsize=10.5, y=.99)
fig.tight_layout(rect=[0, 0, 1, .95])
for ext in ('pdf', 'png'):
    fig.savefig(os.path.join(OUT, 'FigS1_rebuilt.' + ext), dpi=300)
print('\nwrote %s/FigS1_rebuilt.pdf' % OUT)

print('\nwindow contrasts, participant level:')
for c1, c2, lab in CONTRASTS:
    d, tv, p, n, _ = paired(c1, c2)
    print('  %-36s mean %+.3f  t=%.3f  p=%.4f  n=%d'
          % (lab.replace('\n', ' '), d.mean(), tv, p, n))
