"""Figure 1 sketch: task and behaviour.

A  the three wheel types
B  proportion of high-risk choices per participant, by wheel
C  previous-trial cells, the null result replacing the submitted 1E and 1F
D  decision time by the wheel on the preceding trial
E  position in the session: risky choices and decision time
F  fitted utility curvature per participant, from the R3.3 model

Built from trial_table.csv and r3_3_joint/eu_fits.csv.
Writes only under ${WOF_WORK}/.
"""
import os, sys
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = '${WOF_WORK}'
B    = os.path.join(ROOT, 'wof_revision', 'derivatives')
OUT  = os.path.join(B, 'fig1_assembled')
if not os.path.realpath(OUT).startswith(ROOT + os.sep):
    sys.exit('refusing to write outside ' + ROOT)
os.makedirs(OUT, exist_ok=True)

BLUE, RED, PURPLE, GREEN, INK = '#2c7fb8', '#d7301f', '#7b4f9d', '#2e8b74', '#222'

d = pd.read_csv(os.path.join(B, 'trial_table', 'trial_table.csv'))
d = d[d.session == d.groupby("subject").session.transform("min")]
d['wtype'] = np.where(d.wheel.astype(str).str.startswith('5050'), 'balanced',
             np.where(d.wheel.astype(str).str.startswith('thirds'),
                      'mild', 'steep'))
# Restrict to the participants with usable ventral striatal recordings, so
# that Figure 1's sample matches every other figure and the Results.
import glob as _glob
_VS = sorted({os.path.basename(f).split('_')[0] for f in _glob.glob(
    '${WOF_SOURCE}/wof/analysis/striatum_only_revisedSept2026/'
    'beta_band/subject_specific_epochs/*_striatum_betaband_epochs.csv')})
print('participants with VS recordings: %d' % len(_VS))
_before = d.subject.nunique()
d = d[d.subject.astype(str).isin(_VS)]
print('restricted from %d to %d participants' % (_before, d.subject.nunique()))

risk = d[d.wtype != 'balanced'].copy()
print('trials %d (%d with a risk choice), participants %d'
      % (len(d), len(risk), d.subject.nunique()))

fig, AX = plt.subplots(2, 3, figsize=(14.0, 8.2))
ax = AX.ravel()

def missing(a, msg):
    msg = str(msg).replace('\n', ' ')[:90]
    a.axis('off')
    a.text(.5, .5, '\n'.join(msg[i:i+30] for i in range(0, len(msg), 30)),
           ha='center', va='center', fontsize=7, color='#b00')

# --------------------------------------------------------- A  the wheels
try:
    a = ax[0]; a.axis('off')
    specs = [('50/50', 0.5, 100, 0.5, 100, 'both options identical'),
             ('67/33', 0.667, 30, 0.333, 60, 'EV 20.0 and 20.0'),
             ('90/10', 0.900, 15, 0.100, 100, 'EV 13.5 and 10.0')]
    for i, (nm, p1, m1, p2, m2, note) in enumerate(specs):
        cx, cy, r = 0.17 + i * 0.33, 0.56, 0.12
        a.add_artist(plt.matplotlib.patches.Wedge(
            (cx, cy), r, 90, 90 + 360 * p1, fc=BLUE, ec='w', lw=1.4,
            transform=a.transAxes))
        a.add_artist(plt.matplotlib.patches.Wedge(
            (cx, cy), r, 90 + 360 * p1, 450, fc=RED, ec='w', lw=1.4,
            transform=a.transAxes))
        a.text(cx, cy + r + .07, nm, ha='center', fontsize=9.5,
               fontweight='bold', transform=a.transAxes)
        a.text(cx, cy - r - .07,
               '%.0f%% of %d\n%.0f%% of %d\n%s'
               % (100 * p1, m1, 100 * p2, m2, note),
               ha='center', va='top', fontsize=7.5, transform=a.transAxes)
    a.set_title('Three wheel types, each in two colour arrangements',
                fontsize=9, loc='left')
except Exception as e:
    missing(ax[0], 'A: %s' % e)

# ------------------------------------------- B  risky choices by wheel
try:
    a = ax[1]
    g = (risk.groupby(['subject', 'wtype'])['chose_high_risk']
         .mean().unstack().dropna())
    for _, r in g.iterrows():
        a.plot([0, 1], [r['mild'], r['steep']], color='0.75', lw=.9, zorder=1)
    a.scatter(np.zeros(len(g)), g['mild'], s=24, color=GREEN, zorder=2)
    a.scatter(np.ones(len(g)), g['steep'], s=24, color=PURPLE, zorder=2)
    for x, c in [(0, 'mild'), (1, 'steep')]:
        a.plot([x - .18, x + .18], [g[c].mean()] * 2, color='k', lw=2.4,
               zorder=3)
    a.set_xticks([0, 1]); a.set_xticklabels(['67/33', '90/10'], fontsize=9)
    a.set_xlim(-.45, 1.45)
    a.set(ylabel='Proportion of high-risk choices')
    a.annotate('OR 0.19 [0.13, 0.26], p < 0.001', xy=(.5, .96),
               xycoords='axes fraction', ha='center', va='top', fontsize=7.5,
               color='0.3')
    a.set_title('Risk taking follows expected value', fontsize=9, loc='left')
    print('risky rate: mild %.3f, steep %.3f, overall %.3f'
          % (g['mild'].mean(), g['steep'].mean(),
             risk.chose_high_risk.mean()))
except Exception as e:
    missing(ax[1], 'B: %s' % e)

# -------------------------------------------- C  previous-trial cells
try:
    a = ax[2]
    r2 = risk.sort_values(['subject', 'session', 'trial']).copy()
    gb = r2.groupby(['subject', 'session'])
    r2['prev_hi'] = gb['chose_high_risk'].shift(1)
    r2['prev_win'] = gb['won'].shift(1)
    r2 = r2.dropna(subset=['prev_hi', 'prev_win'])
    cells = [(0, 1, 'safe\nthen win'), (0, 0, 'safe\nthen loss'),
             (1, 1, 'risky\nthen win'), (1, 0, 'risky\nthen loss')]
    xs, ms, es, labs = [], [], [], []
    for i, (ph, pw, lab) in enumerate(cells):
        s = (r2[(r2.prev_hi == ph) & (r2.prev_win == pw)]
             .groupby('subject')['chose_high_risk'].mean())
        a.scatter(np.full(len(s), i) + np.random.uniform(-.09, .09, len(s)),
                  s, s=16, color='0.55', alpha=.7, edgecolors='none')
        a.plot([i - .22, i + .22], [s.mean()] * 2, color=INK, lw=2.4)
        a.errorbar([i], [s.mean()], yerr=[s.sem()], color=INK,
                   capsize=4, lw=1.6)
        es.append(s.sem())
        xs.append(i); ms.append(s.mean()); labs.append(lab)
        print('  %-18s n=%2d  mean %.3f' % (lab.replace('\n', ' '),
                                            len(s), s.mean()))
    a.set_xticks(xs); a.set_xticklabels(labs, fontsize=7.5)
    for _l, _m, _e in zip(labs, ms, es):
        print('  %-18s mean %.3f  sem %.3f'
              % (_l.replace(chr(10), ' '), _m, _e))
    a.set(ylabel='Proportion of high-risk choices')
    a.set_title('The previous trial does not change the next choice',
                fontsize=9, loc='left')
except Exception as e:
    missing(ax[2], 'C: %s' % e)

# --------------------------------- D  response time by the previous wheel
try:
    a = ax[3]
    r3 = d.sort_values(['subject', 'session', 'trial']).copy()
    r3['prev'] = r3.groupby(['subject', 'session'])['wtype'].shift(1)
    r3 = r3.dropna(subset=['prev', 'decision_time'])
    order = [('balanced', 'after\nbalanced', '0.55'),
             ('mild', 'after\n67/33', GREEN),
             ('steep', 'after\n90/10', PURPLE)]
    rng = np.random.default_rng(1)
    g = (r3.groupby(['subject', 'prev'])['decision_time'].mean().unstack())
    for i, (k, lab, col) in enumerate(order):
        if k not in g.columns:
            continue
        v = g[k].dropna()
        a.scatter(np.full(len(v), i) + rng.uniform(-.1, .1, len(v)), v,
                  s=22, color=col, alpha=.6, edgecolors='none')
        a.plot([i - .22, i + .22], [v.mean()] * 2, color=INK, lw=2.4)
        a.errorbar([i], [v.mean()], yerr=[v.sem()], color=INK, capsize=4,
                   lw=1.6)
        print('  %-16s n=%2d  mean %.3f s' % (lab.replace(chr(92) + 'n', ' '),
                                              len(v), v.mean()))
    a.set_xticks(range(len(order)))
    a.set_xticklabels([o[1] for o in order], fontsize=8)
    a.set(ylabel='Response time (s)')
    a.annotate('vs balanced: 67/33 +0.021 (p = 0.55)\n'
               '90/10 +0.118 (p = 0.001)',
               xy=(0.03, 0.96), xycoords='axes fraction', va='top',
               fontsize=7, color='0.3')
    a.set_title('A preceding 90/10 wheel slows the next response',
                fontsize=9, loc='left')
except Exception as e:
    missing(ax[3], 'D: %s' % e)

# ------------------------------------------------ E  across the session
try:
    a = ax[4]
    r4 = risk.copy()
    rt = (r4.pivot_table(index='trial', columns='subject',
                         values='decision_time'))
    rt = rt.sort_index()
    m = rt.mean(1).rolling(9, center=True, min_periods=3).mean()
    s = rt.sem(1).rolling(9, center=True, min_periods=3).mean()
    a.plot(rt.index, m, color=BLUE, lw=1.8)
    a.fill_between(rt.index, m - s, m + s, color=BLUE, alpha=.2, lw=0)
    a.set(xlabel='Trial', ylabel='Decision time (s)')
    a.tick_params(axis='y', colors=BLUE)
    a.yaxis.label.set_color(BLUE)

    a2 = a.twinx()
    r4['bin'] = ((r4.trial - 1) // 10) * 10 + 5
    pr = r4.groupby(['subject', 'bin'])['chose_high_risk'].mean().unstack()
    a2.errorbar(pr.columns, pr.mean(), yerr=pr.sem(), fmt='-o', color=RED,
                lw=1.6, ms=4, capsize=3)
    a2.set_ylabel('Proportion high-risk')
    a2.tick_params(axis='y', colors=RED)
    a2.yaxis.label.set_color(RED)
    a.set_title('Decisions get faster and riskier across the session',
                fontsize=9, loc='left')
    print('decision time: first 10 trials %.3f s, last 10 %.3f s'
          % (rt.loc[rt.index <= 10].stack().mean(),
             rt.loc[rt.index > rt.index.max() - 10].stack().mean()))
except Exception as e:
    missing(ax[4], 'E: %s' % e)

# ------------------------------------------------- F  utility curvature
try:
    a = ax[5]
    F = pd.read_csv(os.path.join(B, 'r3_3_joint', 'eu_fits.csv'))
    v = F.alpha.values
    a.scatter(v, np.random.uniform(-.25, .25, len(v)), s=28, color=INK,
              alpha=.7, edgecolors='none')
    a.axvline(1.0, color=RED, ls='--', lw=1.2)
    a.text(1.02, .42, 'risk neutral', color=RED, fontsize=7.5, rotation=90,
           va='top')
    a.set_yticks([]); a.set_ylim(-.6, .6)
    a.set(xlabel='Fitted utility exponent (alpha)')
    a.set_title('Median utility exponent %.2f' % np.median(v),
                fontsize=9, loc='left')
    print('alpha median %.3f, %d of %d below 1'
          % (np.median(v), int((v < 1).sum()), len(v)))
except Exception as e:
    missing(ax[5], 'F: %s' % e)

for i, a in enumerate(ax):
    a.text(-0.08, 1.06, 'ABCDEF'[i], transform=a.transAxes,
           fontsize=12, fontweight='bold', va='top')

fig.tight_layout(w_pad=2.2, h_pad=2.8)
for e in ('pdf', 'png'):
    fig.savefig(os.path.join(OUT, 'fig1_assembled.' + e),
                dpi=300 if e == 'png' else None)
print('\nwrote fig1_assembled.{pdf,png} in %s' % OUT)
