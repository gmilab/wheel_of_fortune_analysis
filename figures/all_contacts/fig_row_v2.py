import os
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Patch
matplotlib.rcParams['pdf.fonttype'] = 42
matplotlib.rcParams['ps.fonttype'] = 42

B = '${WOF_WORK}/wof_revision/derivatives'
S = os.path.join(B, 'nmf_summary')
COMP = os.environ.get('COMP', 'low_win_lose')
MOT = int(os.environ.get('MOT', '2'))
FS = float(os.environ.get('FS', '9'))
NTOP = int(os.environ.get('NTOP', '10'))
WIDTH = float(os.environ.get('WIDTH', '13.0'))
HEIGHT = float(os.environ.get('HEIGHT', '3.6'))
VSL = 'VS (manual)'
FORCE = ('N_Acc_L', 'Caudate_L', 'Putamen_L', VSL)
LM = os.path.join(B, 'region_specific_tfr_lmers', COMP)
NMF = os.path.join(B, 'nmf_rerun_Oct2026', COMP)
DIRN = {'low_win_lose': 'negative = loss > win',
        'high_spinner_low_spinner': 'positive = low risk > high risk'}
WINBOX = {'low_win_lose': (1, 4, -0.05, 0.2),
          'high_spinner_low_spinner': (19, 25, -0.12, 0.0)}

NAMES = {
 'N_Acc_L': 'Nucleus accumbens', 'Caudate_L': 'Caudate nucleus',
 'Putamen_L': 'Putamen', 'Pallidum_L': 'Globus pallidus',
 VSL: 'Ventral striatum (manual)',
 'Precentral_L': 'Precentral gyrus', 'Postcentral_L': 'Postcentral gyrus',
 'Paracentral_Lobule_L': 'Paracentral lobule',
 'Rolandic_Oper_L': 'Rolandic operculum', 'Insula_L': 'Insula',
 'Heschl_L': 'Heschl gyrus',
 'Supp_Motor_Area_L': 'Supplementary motor area',
 'Frontal_Inf_Oper_L': 'Inferior frontal gyrus, opercular part',
 'Frontal_Inf_Tri_L': 'Inferior frontal gyrus, triangular part',
 'Frontal_Sup_2_L': 'Superior frontal gyrus',
 'Frontal_Sup_Medial_L': 'Superior frontal gyrus, medial',
 'Frontal_Mid_2_L': 'Middle frontal gyrus',
 'Cingulate_Post_L': 'Posterior cingulate gyrus',
 'Cingulate_Mid_L': 'Middle cingulate gyrus',
 'Cingulate_Ant_L': 'Anterior cingulate gyrus',
 'ACC_pre_L': 'Pregenual anterior cingulate cortex',
 'ParaHippocampal_L': 'Parahippocampal gyrus',
 'Hippocampus_L': 'Hippocampus', 'Amygdala_L': 'Amygdala',
 'Lingual_L': 'Lingual gyrus', 'SupraMarginal_L': 'Supramarginal gyrus',
 'Angular_L': 'Angular gyrus', 'Parietal_Sup_L': 'Superior parietal gyrus',
 'Parietal_Inf_L': 'Inferior parietal gyrus',
 'Temporal_Sup_L': 'Superior temporal gyrus',
 'Temporal_Mid_L': 'Middle temporal gyrus',
 'Temporal_Inf_L': 'Inferior temporal gyrus',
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
    if k in NAMES:
        return NAMES[k]
    MISSED.append(k)
    s = k[:-2] if k.endswith('_L') or k.endswith('_R') else k
    return s.replace('_', ' ')


def clean(ix):
    return [str(i).replace('tfr_lmer_', '').replace('.csv', '') for i in ix]


def grid(roi):
    f = os.path.join(LM, 'tfr_lmer_%s.csv' % roi)
    if not os.path.exists(f):
        return None
    return pd.read_csv(f).pivot(index='freq', columns='time', values='tstat')


Wsub = pd.read_csv(os.path.join(NMF, 'region_motif_weights_substituted.csv'),
                   index_col=0)
Wraw = pd.read_csv(os.path.join(NMF, 'region_motif_weights.csv'), index_col=0)
Wsub.index, Wraw.index = clean(Wsub.index), clean(Wraw.index)
csub, craw = Wsub.iloc[:, MOT - 1], Wraw.iloc[:, MOT - 1]

shared = craw.index.intersection(csub.index)
diff = (craw.loc[shared] - csub.loc[shared]).abs()
big = diff[diff > 1e-9].index.tolist()
print('regions where substituted and raw weights differ:', big)
if big and big != ['N_Acc_L']:
    print('  WARNING: expected only N_Acc_L to differ. Check before using.')

col = craw.copy()
s = col.sort_values(ascending=False).head(NTOP)
for f in ('N_Acc_L', 'Caudate_L', 'Putamen_L'):
    if f in col.index and f not in s.index:
        s = pd.concat([s, col.loc[[f]]])
if 'N_Acc_L' in csub.index:
    s = pd.concat([s, pd.Series({VSL: float(csub.loc['N_Acc_L'])})])
else:
    print('WARNING: no N_Acc_L row in the substituted weights, VS row omitted')
s = s.sort_values(ascending=True)
order = list(s.index)

ef = pd.read_csv(os.path.join(S, 'coverage_adjusted_%s_withVS.csv' % COMP)
                 ).set_index('region')
raw = [float(ef.loc[r, 'mean_t']) if r in ef.index else np.nan for r in order]
cov = [float(ef.loc[r, 'adj_t_new']) if r in ef.index else np.nan for r in order]
lab = [pretty(r) for r in order]

Hp = np.load(os.path.join(NMF, 'H_pos.npy'))[MOT - 1]
Hn = np.load(os.path.join(NMF, 'H_neg.npy'))[MOT - 1]
g0 = next(g for g in (grid(r) for r in order) if g is not None)
ext = [float(g0.columns.min()), float(g0.columns.max()),
       float(g0.index.min()), float(g0.index.max())]

fig, ax = plt.subplots(1, 4, figsize=(WIDTH, HEIGHT),
                       gridspec_kw=dict(width_ratios=[1.25, 1.25, 1.0, 1.25],
                                        wspace=0.30))
for a, M, t, cm in ((ax[0], Hp, 'Positive channels', 'Reds'),
                    (ax[1], Hn, 'Negative channels', 'Blues')):
    im = a.imshow(M, aspect='auto', origin='lower', extent=ext, cmap=cm)
    a.axvline(0, color='k', lw=0.8, ls='--')
    if COMP in WINBOX:
        f0, f1, t0, t1 = WINBOX[COMP]
        a.add_patch(Rectangle((t0, f0), t1 - t0, f1 - f0, fill=False,
                              edgecolor='k', lw=1.3, ls=':'))
    a.set_title(t, fontsize=FS)
    a.set_xlabel('Time (s)', fontsize=FS)
    a.set_ylabel('Frequency (Hz)', fontsize=FS)
    a.tick_params(labelsize=FS)
    cb = fig.colorbar(im, ax=a, fraction=0.046, pad=0.03)
    cb.ax.tick_params(labelsize=FS - 1)
    cb.set_label('Motif %d loading' % MOT, fontsize=FS - 1)

y = np.arange(len(order))
bc = ['#8c5a3c' if o in FORCE else '#9aa0a6' for o in order]
ax[2].barh(y, s.values, color=bc, height=0.72)
ax[2].set_yticks(y); ax[2].set_yticklabels(lab, fontsize=FS)
ax[2].set_xlabel('Motif %d weight' % MOT, fontsize=FS)
ax[2].legend(handles=[Patch(facecolor='#8c5a3c', label='Striatal'),
                      Patch(facecolor='#9aa0a6', label='Other regions')],
             fontsize=FS - 2, frameon=False, loc='lower right')

h = 0.36
ax[3].barh(y + h / 2, np.nan_to_num(raw), height=h, color='#3b6ea5',
           label='Raw')
ax[3].barh(y - h / 2, np.nan_to_num(cov), height=h, color='#9bbcdd',
           label='Coverage-adjusted')
ax[3].axvline(0, color='k', lw=0.6)
ax[3].set_yticks(y); ax[3].set_yticklabels([])
ax[3].set_xlabel('Mean t in window\n(%s)' % DIRN.get(COMP, ''), fontsize=FS)
ax[3].legend(fontsize=FS - 1, frameon=False, loc='lower right')

for a in (ax[2], ax[3]):
    a.tick_params(labelsize=FS)
    a.set_ylim(-0.6, len(order) - 0.4)
    for sp in ('top', 'right'):
        a.spines[sp].set_visible(False)

stem = os.path.join(S, 'RowV2_%s_motif%d' % (COMP, MOT))
for e in ('pdf', 'png', 'svg'):
    fig.savefig(stem + '.' + e, bbox_inches='tight',
                dpi=300 if e == 'png' else None)
print('wrote %s.{pdf,png,svg}' % stem)
if MISSED:
    print('NOT in dictionary:', sorted(set(MISSED)))
print('\nregion, motif weight, raw mean t, coverage-adjusted')
for l, w, r, c in zip(lab[::-1], s.values[::-1], raw[::-1], cov[::-1]):
    print('  %-42s %6.3f %8.3f %8.3f' % (l, w, r, c))
