"""Figure 1 panels C and G, rebuilt on the 19 participants with recordings.

C  proportion selected and win rate, horizontal bars grouped by wheel type
   and coloured by selection, with individual participants overlaid
G  sample characteristics: sex, clinical laterality, ADHD, age at surgery

Aggregate output only. Writes only under ${WOF_WORK}/.
"""
import os, sys, glob
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from scipy import stats

ROOT = '${WOF_WORK}'
B    = os.path.join(ROOT, 'wof_revision', 'derivatives')
M    = '${WOF_SOURCE}/seeg/metadata/'
OUT  = os.path.join(B, 'fig1_panels_cg')
if not os.path.realpath(OUT).startswith(ROOT + os.sep):
    sys.exit('refusing to write outside ' + ROOT)
os.makedirs(OUT, exist_ok=True)

NEUTRAL, LOW, HIGH, INK = '#A8D5BA', '#A9CDE9', '#F2A89E', '#222'

d = pd.read_csv(os.path.join(B, 'trial_table', 'trial_table.csv'))
d = d[d.session == d.groupby("subject").session.transform("min")]
d['wtype'] = np.where(d.wheel.astype(str).str.startswith('5050'), 'balanced',
             np.where(d.wheel.astype(str).str.startswith('thirds'),
                      'slightly', 'highly'))

VS = sorted({os.path.basename(f).split('_')[0] for f in glob.glob(
    '${WOF_SOURCE}/wof/analysis/striatum_only_revisedSept2026/'
    'beta_band/subject_specific_epochs/*_striatum_betaband_epochs.csv')})
d = d[d.subject.astype(str).isin(VS)]
print('participants: %d' % d.subject.nunique())

d['cat'] = np.where(d.wtype == 'balanced', 'neutral',
            np.where(d.chose_high_risk == 1, 'high', 'low'))

# rows top to bottom, with the group each belongs to
ROWS = [('balanced', 'neutral', NEUTRAL),
        ('slightly', 'low',     LOW),
        ('slightly', 'high',    HIGH),
        ('highly',   'low',     LOW),
        ('highly',   'high',    HIGH)]
GROUPS = [('Balanced', [0]), ('Slightly\nimbalanced', [1, 2]),
          ('Highly\nimbalanced', [3, 4])]
YPOS = [0, 1.4, 2.3, 3.7, 4.6]

prop = (d.groupby(['subject', 'wtype'])['cat']
        .value_counts(normalize=True).rename('v').reset_index())
winr = (d.groupby(['subject', 'wtype', 'cat'])['won'].mean()
        .rename('v').reset_index())

fig = plt.figure(figsize=(13.4, 5.4))
axP = fig.add_axes([0.085, 0.17, 0.165, 0.70])
axW = fig.add_axes([0.285, 0.17, 0.165, 0.70])
rng = np.random.default_rng(0)

for a, src, ttl in ((axP, prop, 'Proportion Selected'),
                    (axW, winr, 'Win Rate')):
    print('\n%s' % ttl)
    for y, (wt, cat, col) in zip(YPOS, ROWS):
        v = src[(src.wtype == wt) & (src.cat == cat)]['v'].values
        if not len(v):
            continue
        a.barh(y, v.mean(), height=0.78, color=col, edgecolor='none',
               zorder=1)
        if v.std() > 0:
            a.errorbar(v.mean(), y, xerr=v.std(ddof=1) / np.sqrt(len(v)),
                       color='k', lw=1.0, capsize=0, zorder=3)
        a.scatter(v, np.full(len(v), y) + rng.uniform(-.22, .22, len(v)),
                  s=11, color=INK, alpha=.55, edgecolors='none', zorder=4)
        print('  %-9s %-8s n=%2d  mean %.3f' % (wt, cat, len(v), v.mean()))
    a.set_xlim(0, 1.0)
    a.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    a.set_xticklabels(['0.00', '0.25', '0.50', '0.75', '1.00'], fontsize=9.5)
    a.set_xlabel(ttl, fontsize=11.5)
    a.set_yticks([])
    a.set_ylim(max(YPOS) + 0.7, min(YPOS) - 0.7)
    for sp in ('top', 'right'):
        a.spines[sp].set_visible(False)
    a.spines['left'].set_visible(a is axP)

for lab, idx in GROUPS:
    yc = np.mean([YPOS[i] for i in idx])
    axP.text(-0.12, yc, lab, transform=axP.get_yaxis_transform(),
             rotation=90, ha='center', va='center', fontsize=10.5)

# significance bracket between the two high-risk bars
_xb = 0.47
_y1, _y2 = YPOS[2], YPOS[4]
axP.plot([_xb, _xb], [_y1, _y2], color='k', lw=1.0, clip_on=False)
for _y in (_y1, _y2):
    axP.plot([_xb - 0.035, _xb], [_y, _y], color='k', lw=1.0, clip_on=False)
axP.text(_xb + 0.04, (_y1 + _y2) / 2,
         'OR 0.19\n[0.13, 0.26]\np < 0.001',
         fontsize=8.5, va='center', ha='left')

axW.legend(handles=[Patch(facecolor=NEUTRAL, label='Neutral'),
                    Patch(facecolor=HIGH, label='High risk'),
                    Patch(facecolor=LOW, label='Low risk')],
           title='Selection', title_fontsize=10, fontsize=9.5,
           frameon=False, loc='upper left', bbox_to_anchor=(1.02, 1.0))
fig.text(0.045, 0.93, 'C', fontsize=12, fontweight='bold')

# ------------------------------------------------------------------ G
try:
    subs = set(d.subject.astype(str).unique())
    dem = pd.read_csv(M + 'demographics.csv',
                      usecols=['id', 'sex', 'age_seeg', 'adhd', 'laterality'])
    dem = dem[dem['id'].astype(str).isin(subs)]
    sex = dem.sex.value_counts()
    lat = dem.laterality.fillna('unknown').astype(str).str.lower().value_counts()
    adhd = (dem.adhd.fillna(0).astype(float).map({1.0: 'Yes', 0.0: 'No'})
            .value_counts())
    age = pd.to_numeric(dem.age_seeg, errors='coerce').dropna()
    print('\npanel G, n = %d' % len(dem))
    print('  sex: %s' % sex.to_dict())
    print('  clinical laterality: %s' % lat.to_dict())
    print('  ADHD: %s' % adhd.to_dict())
    print('  age: median %.1f, range %.1f to %.1f, mean %.1f (SD %.1f)'
          % (age.median(), age.min(), age.max(), age.mean(), age.std()))

    pies = [(sex, 'Sex', ['#FBDCC0', '#E07B4F', '#C25A33']),
            (lat, 'Laterality', ['#DCEBF8', '#A9CDE9', '#5B9BD5', '#bbbbbb']),
            (adhd, 'ADHD Dx', ['#E2F1E6', '#4CAF7D'])]
    for i, (ser, ttl, cols) in enumerate(pies):
        sub = fig.add_axes([0.555 + i * 0.125, 0.52, 0.105, 0.36])
        sub.pie(ser.values,
                labels=['%s %d' % (str(k).capitalize(), v)
                        for k, v in ser.items()],
                colors=cols[:len(ser)], wedgeprops=dict(width=.45),
                textprops=dict(fontsize=6.5), startangle=90)
        sub.set_title(ttl, fontsize=8.5)

    sub = fig.add_axes([0.575, 0.14, 0.40, 0.30])
    bins = np.arange(np.floor(age.min()), np.ceil(age.max()) + 1, 1)
    sub.hist(age, bins=bins, color='#A9CDE9', alpha=.9, edgecolor='w')
    kde = stats.gaussian_kde(age)
    xs = np.linspace(age.min() - 1, age.max() + 1, 300)
    sub.plot(xs, kde(xs) * len(age), color=INK, lw=1.6)
    sub.set(xlabel='Age at surgery (years)', ylabel='Participants')
    sub.set_title('n = %d, median %.1f, range %.1f to %.1f'
                  % (len(age), age.median(), age.min(), age.max()),
                  fontsize=8)
    for sp in ('top', 'right'):
        sub.spines[sp].set_visible(False)
    fig.text(0.525, 0.93, 'G', fontsize=12, fontweight='bold')
except Exception as e:
    fig.text(0.6, 0.5, 'G failed: %s' % e, fontsize=8, color='#b00')

for ext in ('pdf', 'png'):
    fig.savefig(os.path.join(OUT, 'fig1_panels_CG.' + ext), dpi=300)
print('\nwrote fig1_panels_CG.{pdf,png} in %s' % OUT)
