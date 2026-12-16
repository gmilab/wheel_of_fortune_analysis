import os
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
matplotlib.rcParams['pdf.fonttype'] = 42
matplotlib.rcParams['ps.fonttype'] = 42

B = '${WOF_WORK}/wof_revision/derivatives'
S = os.path.join(B, 'nmf_summary')
COMP = os.environ.get('COMP', 'low_win_lose')
MOT = int(os.environ.get('MOT', '2'))
FS = float(os.environ.get('FS', '9'))
NTOP = int(os.environ.get('NTOP', '10'))
FORCE = ('N_Acc_L', 'Caudate_L', 'Putamen_L')

NAMES = {
 'N_Acc_L': 'Nucleus accumbens', 'Caudate_L': 'Caudate nucleus',
 'Putamen_L': 'Putamen', 'Pallidum_L': 'Globus pallidus',
 'Precentral_L': 'Precentral gyrus', 'Postcentral_L': 'Postcentral gyrus',
 'Paracentral_Lobule_L': 'Paracentral lobule',
 'Rolandic_Oper_L': 'Rolandic operculum', 'Insula_L': 'Insula',
 'Supp_Motor_Area_L': 'Supplementary motor area',
 'Frontal_Inf_Oper_L': 'Inferior frontal gyrus, opercular part',
 'Frontal_Inf_Tri_L': 'Inferior frontal gyrus, triangular part',
 'Frontal_Sup_2_L': 'Superior frontal gyrus',
 'Frontal_Mid_2_L': 'Middle frontal gyrus',
 'Cingulate_Post_L': 'Posterior cingulate gyrus',
 'Cingulate_Mid_L': 'Middle cingulate gyrus',
 'Cingulate_Ant_L': 'Anterior cingulate gyrus',
 'ParaHippocampal_L': 'Parahippocampal gyrus',
 'Hippocampus_L': 'Hippocampus', 'Amygdala_L': 'Amygdala',
 'Lingual_L': 'Lingual gyrus', 'SupraMarginal_L': 'Supramarginal gyrus',
 'Angular_L': 'Angular gyrus', 'Parietal_Sup_L': 'Superior parietal gyrus',
 'Parietal_Inf_L': 'Inferior parietal gyrus',
 'Temporal_Sup_L': 'Superior temporal gyrus',
 'Temporal_Mid_L': 'Middle temporal gyrus',
 'Temporal_Pole_Mid_L': 'Middle temporal pole',
 'Thal_VPL_L': 'Thalamus, ventral posterolateral nucleus',
 'Thal_VA_L': 'Thalamus, ventral anterior nucleus',
 'Thal_MDm_L': 'Thalamus, mediodorsal nucleus (medial)',
 'Thal_MDl_L': 'Thalamus, mediodorsal nucleus (lateral)',
 'Thal_IL_L': 'Thalamus, intralaminar nuclei',
 'Thal_PuA_L': 'Thalamus, anterior pulvinar',
 'Thal_PuI_L': 'Thalamus, inferior pulvinar',
 'Thal_PuM_L': 'Thalamus, medial pulvinar',
 'Thal_LGN_L': 'Thalamus, lateral geniculate nucleus',
}
MISSED = []


def pretty(k):
    if k == 'VS (manual)':
        return 'Ventral striatum'
    if k == 'N_Acc_L':
        return 'Nucleus accumbens'
    if k in NAMES:
        return NAMES[k]
    MISSED.append(k)
    s = k[:-2] if k.endswith('_L') or k.endswith('_R') else k
    return s.replace('_', ' ')


W = pd.read_csv(os.path.join(B, 'nmf_rerun_Oct2026', COMP,
                             'region_motif_weights_substituted.csv'),
                index_col=0)
W.index = [str(i).replace('tfr_lmer_', '').replace('.csv', '') for i in W.index]
col = W.iloc[:, MOT - 1]
s = col.sort_values(ascending=False).head(NTOP)
for f in FORCE:
    if f in col.index and f not in s.index:
        s = pd.concat([s, col.loc[[f]]])
s = s.sort_values(ascending=True)
order = list(s.index)

eff = pd.read_csv(os.path.join(S, 'window_effect_by_region_%s.csv' % COMP))
eff = eff.set_index('region')
adj = pd.read_csv(os.path.join(S, 'coverage_adjusted_%s.csv' % COMP))
print('coverage file columns:', adj.columns.tolist())
acol = next((c for c in adj.columns
             if 'adj' in c.lower() or 'resid' in c.lower()), None)
adj = adj.set_index(adj.columns[0])
if acol is None:
    print('WARNING: no adjusted column found, drawing raw only')

raw, cov, lab = [], [], []
for roi in order:
    key = roi
    raw.append(float(eff.loc[key, 'mean_t']) if key in eff.index else np.nan)
    v = np.nan
    if acol is not None:
        for k in (key, roi):
            if k in adj.index:
                v = float(adj.loc[k, acol]); break
    cov.append(v)
    lab.append(pretty(roi))

y = np.arange(len(order))
fig, ax = plt.subplots(1, 2, figsize=(9.0, 3.6),
                       gridspec_kw=dict(width_ratios=[1.0, 1.25], wspace=0.08))

cb = ['#8c5a3c' if o in FORCE else '#9aa0a6' for o in order]
ax[0].barh(y, s.values, color=cb, height=0.72)
ax[0].set_yticks(y); ax[0].set_yticklabels(lab, fontsize=FS)
ax[0].set_xlabel('Motif weight', fontsize=FS)

h = 0.36
ax[1].barh(y + h / 2, np.nan_to_num(raw), height=h, color='#3b6ea5',
           label='Raw')
if acol is not None:
    ax[1].barh(y - h / 2, np.nan_to_num(cov), height=h, color='#9bbcdd',
               label='Coverage-adjusted')
ax[1].axvline(0, color='k', lw=0.6)
ax[1].set_yticks(y); ax[1].set_yticklabels([])
ax[1].set_xlabel('Mean t in window', fontsize=FS)
ax[1].legend(fontsize=FS - 1, frameon=False, loc='lower right')

for a in ax:
    a.tick_params(labelsize=FS)
    a.set_ylim(-0.6, len(order) - 0.4)
    for sp in ('top', 'right'):
        a.spines[sp].set_visible(False)

stem = os.path.join(S, 'Bars_%s_motif%d' % (COMP, MOT))
for e in ('pdf', 'png', 'svg'):
    fig.savefig(stem + '.' + e, bbox_inches='tight',
                dpi=300 if e == 'png' else None)
print('wrote %s.{pdf,png,svg}' % stem)
if MISSED:
    print('\nNOT in the name dictionary, send me these:', sorted(set(MISSED)))
print('\nregion, motif weight, raw mean t, adjusted')
for l, w, r, c in zip(lab[::-1], s.values[::-1], raw[::-1], cov[::-1]):
    print('  %-42s %6.3f %7.3f %7.3f' % (l, w, r, c))
