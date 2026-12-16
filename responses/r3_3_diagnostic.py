"""R3.3 prerequisite: is colour confounded with side, and side with risk?

build_trial_table.py line 194 sets chose_left = (selection == 1) on the
Methods statement that colour 1 was always shown on the left. If colour 1 is
also always the safe option, then side, colour and risk cannot be separated
and the joint model R3.3 asks for cannot carry three distinct bias terms.
Read-only.
"""
import pandas as pd, numpy as np

TT = '${WOF_WORK}/wof_revision/derivatives/trial_table/trial_table.csv'
d = pd.read_csv(TT)

print('trials %d, participants %d\n' % (len(d), d.subject.nunique()))

print('=== 1. which colour is the risky option, per wheel ===')
for w, g in d.groupby('wheel'):
    print('wheel %s' % w)
    for sel, gg in g.groupby('selection'):
        print('  selection(colour) %s: chosen p=%.3f m=%.0f, n=%d, '
              'chose_high_risk mean=%.3f'
              % (sel, gg.chosen_prob.mean(), gg.chosen_magnitude.mean(),
                 len(gg), gg.chose_high_risk.mean()))

print('\n=== 2. chose_left against chose_high_risk ===')
ct = pd.crosstab(d.chose_left, d.chose_high_risk)
print(ct.to_string())
ok = d[['chose_left', 'chose_high_risk']].dropna()
print('correlation %.4f' % ok.chose_left.corr(ok.chose_high_risk))
print('chose_left + chose_high_risk == 1 on %.1f%% of trials'
      % (100 * ((ok.chose_left + ok.chose_high_risk) == 1).mean()))

print('\n=== 3. does the colour-to-risk mapping ever vary ===')
m = (d.groupby(['wheel', 'selection'])['chose_high_risk']
      .agg(['mean', 'size']))
print(m.to_string())
print('\nif every mean is exactly 0 or 1, colour determines risk entirely')

print('\n=== 4. per-participant side preference ===')
s = d.groupby('subject')['chose_left'].mean()
print('chose_left rate: median %.3f, range %.3f to %.3f'
      % (s.median(), s.min(), s.max()))
