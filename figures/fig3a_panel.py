"""New panel A: pre-choice ventral striatal beta and the upcoming choice."""
import os
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import ttest_1samp

CACHE = ('${WOF_WORK}/wof_revision/derivatives/fig3a_methods/'
         'beta2d_multitaper_karim.npz')
OUT = '${WOF_WORK}/wof_revision/derivatives/fig3a_panel'
BAND = (13, 30)
PRE = (-0.12, 0.0)
SAFE, RISKY = 'low_spinner', 'high_spinner'
OR_TXT = 'OR 0.73 [0.62, 0.86], p < 0.001'
PERM_TXT = 'permutation p = 0.002'
DDM_TXT = 'DDM drift -0.123 [-0.192, -0.053]'

os.makedirs(OUT, exist_ok=True)
z = np.load(CACHE, allow_pickle=True)
X, subj, cond, times, freqs = z['X'], z['subj'], z['cond'], z['times'], z['freqs']
fm = (freqs >= BAND[0]) & (freqs <= BAND[1])
B = X[:, fm, :].mean(axis=1)

print(f'{len(np.unique(subj))} participants, {len(B)} choice-locked trials')
print(pd.Series(cond).value_counts().to_string())

subs = np.unique(subj)
safe_tc, risky_tc, diffs, keep = [], [], [], []
for s in subs:
    m = subj == s
    a, b = B[m & (cond == SAFE)], B[m & (cond == RISKY)]
    if len(a) < 3 or len(b) < 3:
        print(f'  {s}: too few trials ({len(a)} safe, {len(b)} risky), excluded')
        continue
    safe_tc.append(a.mean(0)); risky_tc.append(b.mean(0)); keep.append(s)
    w = (times >= PRE[0]) & (times <= PRE[1])
    diffs.append(a[:, w].mean() - b[:, w].mean())

safe_tc, risky_tc = np.array(safe_tc), np.array(risky_tc)
diffs = np.array(diffs); n = len(keep)
t = ttest_1samp(diffs, 0)
print(f'\npre-choice window {PRE[0]} to {PRE[1]} s, {BAND[0]}-{BAND[1]} Hz')
print(f'  mean difference (safe minus risky) = {diffs.mean():+.3f}')
print(f'  t({n-1}) = {t.statistic:+.2f}, p = {t.pvalue:.4f}, '
      f'{(diffs > 0).sum()}/{n} participants positive')

fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0),
                         gridspec_kw={'width_ratios': [1.6, 1]})
ax = axes[0]
for arr, col, lab in [(safe_tc, '#2166ac', 'chose low risk'),
                      (risky_tc, '#b2182b', 'chose high risk')]:
    m, se = arr.mean(0), arr.std(0, ddof=1) / np.sqrt(len(arr))
    ax.plot(times, m, color=col, lw=2, label=lab)
    ax.fill_between(times, m - se, m + se, color=col, alpha=0.2, lw=0)
ax.axvline(0, color='0.4', lw=1, ls='--')
ax.axvspan(PRE[0], PRE[1], color='0.85', alpha=0.6, zorder=0)
ax.set_xlim(-0.75, 0.5)
ax.set_xlabel('Time from choice (s)')
ax.set_ylabel(f'Beta power, {BAND[0]} to {BAND[1]} Hz (z)')
ax.set_title(f'A   Pre-choice beta, n = {n}', loc='left', fontsize=11)
ax.legend(frameon=False, fontsize=9, loc='upper left')
ax.spines[['top', 'right']].set_visible(False)

ax = axes[1]
ax.axhline(0, color='0.6', lw=0.8, ls='--')
x = np.random.default_rng(1).normal(0, 0.045, n)
ax.scatter(x, diffs, s=45, facecolor='#6a9fb5', edgecolor='black',
           linewidth=0.8, alpha=0.9, zorder=3)
ax.boxplot(diffs, positions=[0], widths=0.34, showfliers=False,
           medianprops=dict(color='#b2182b', lw=2))
ax.set_xlim(-0.4, 0.4); ax.set_xticks([])
ax.set_ylabel('Beta difference,\nlow risk minus high risk (z)')
ax.set_title('B   Per participant', loc='left', fontsize=11)
ax.spines[['top', 'right']].set_visible(False)
ax.text(0.5, -0.12, f'{(diffs > 0).sum()} of {n} above zero',
        transform=ax.transAxes, ha='center', fontsize=8.5, color='0.35')

fig.text(0.01, 0.015,
         f'Single-trial logistic regression, choice on pre-choice beta with wheel '
         f'type controlled: {OR_TXT}; {PERM_TXT}.\n'
         f'Analysis window selected for each participant from the other 18. '
         f'In the diffusion model the same signal acts on drift: {DDM_TXT}.',
         fontsize=8, color='0.3', va='bottom', linespacing=1.6)
fig.tight_layout(rect=(0, 0.13, 1, 1))
for ext in ('png', 'pdf'):
    p = os.path.join(OUT, f'fig3a_panel.{ext}')
    fig.savefig(p, dpi=300); print('Written:', p)
