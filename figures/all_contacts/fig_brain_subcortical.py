"""Volumetric slices through the striatum and thalamus.

The surface renders cannot show subcortical structures, which is where this
paper's strongest effects are: caudate is 2nd of 52 on the pre-choice beta
effect, and the VS and accumbens are 1st and 2nd on the outcome effect.
"""
import os
import matplotlib
matplotlib.use('Agg')
matplotlib.rcParams.update({'pdf.fonttype': 42, 'ps.fonttype': 42,
    'font.family': 'sans-serif',
    'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans']})
import numpy as np, pandas as pd, matplotlib.pyplot as plt
import nibabel as nib
from nilearn import datasets, plotting
from sklearn.decomposition import PCA

D = '${WOF_WORK}/wof_revision/derivatives/nmf_rerun_Oct2026'
OUT = '${WOF_WORK}/wof_revision/derivatives/brain_renders'
ATLAS = '${WOF_SOURCE}/utilities/aal_v3/AAL3v1_1mm.nii.gz'
LABELS = '${WOF_SOURCE}/utilities/aal_v3/AAL3v1_1mm.nii.txt'
CUTS = [-14, -6, 2, 10, 18]
SUBC = ['Caudate_L', 'Putamen_L', 'Pallidum_L', 'N_Acc_L', 'Thal_VL_L',
        'Thal_VPL_L', 'Thal_IL_L', 'Thal_MDm_L', 'Thal_PuA_L', 'Thal_PuI_L',
        'Thal_PuL_L', 'Amygdala_L', 'Hippocampus_L', 'Insula_L']

WANT = [('high_spinner_low_spinner', 'nmf', 2, 'VS motif'),
        ('high_spinner_low_spinner', 'nmf', 3, 'fronto-motor beta motif'),
        ('low_win_lose', 'nmf', 2, 'VS motif'),
        ('high_spinner_low_spinner', 'pca', 3, 'amygdala/pulvinar component')]

os.makedirs(OUT, exist_ok=True)
atlas = nib.load(ATLAS)
lab = pd.read_csv(LABELS, sep=' ', header=None)
lab.rename(columns={2: 'indices', 1: 'labels'}, inplace=True)
base = atlas.get_fdata()
tmpl = datasets.load_mni152_template(resolution=1)


def fill(d):
    vol = np.zeros_like(base)
    for roi, val in d.items():
        if roi not in SUBC:
            continue
        idx = lab.loc[lab['labels'] == roi, 'indices'].values
        if len(idx):
            vol[base == int(idx[0])] = val
    return nib.Nifti1Image(vol, atlas.affine, atlas.header)


for comp, kind, idx, note in WANT:
    if kind == 'nmf':
        w = pd.read_csv(os.path.join(D, comp,
                        'region_motif_weights_filtered.csv'), index_col=0)
        w.index = [str(i).replace('tfr_lmer_', '').replace('.csv', '')
                   for i in w.index]
        vals = w.iloc[:, idx - 1]
        cmap, lbl = 'Reds', 'NMF Motif%d weights' % idx
        tag = 'nmf_motif%d' % idx
    else:
        X = np.load(os.path.join(D, comp, 'X_signed.npy'))
        names = [n.replace('tfr_lmer_', '').replace('.csv', '')
                 for n in open(os.path.join(D, comp, 'roi_names.txt')
                               ).read().split('\n') if n]
        S = PCA(n_components=max(3, idx)).fit_transform(X)
        vals = pd.Series(S[:, idx - 1], index=names)
        vals = vals[[n for n in vals.index if n != 'VS']]
        cmap, lbl = 'RdBu_r', 'PCA PC%d loadings (signed)' % idx
        tag = 'pca_pc%d' % idx

    img = fill(vals.to_dict())
    _sub = [r for r in SUBC if r in vals.index]
    vmax = float(vals[_sub].abs().max()) if _sub else 0.0
    if vmax == 0.0:
        vmax = float(vals.abs().max())
    fig = plt.figure(figsize=(13, 3.2))
    plotting.plot_stat_map(img, bg_img=tmpl, display_mode='z',
                           cut_coords=CUTS, cmap=cmap, vmax=vmax,
                           threshold=vmax * 1e-6, colorbar=True,
                           black_bg=False, figure=fig,
                           title='%s   %s   (%s)' % (comp, lbl, note))
    p = '%s/brain_%s_%s_subcortical.png' % (OUT, comp, tag)
    fig.savefig(p, dpi=250, bbox_inches='tight')
    fig.savefig(p[:-4] + '.pdf', bbox_inches='tight')
    plt.close(fig)

    present = [r for r in SUBC if r in vals.index]
    s = vals[present]
    nz = s[s != 0]
    nz = nz.reindex(nz.abs().sort_values(ascending=False).index)
    print('\n%s  %s  (%s)' % (comp, lbl, note))
    print('  subcortical and limbic weights, non-zero only (%d of %d):'
          % (len(nz), len(present)))
    for r, v in nz.items():
        rk = int((vals.abs() > abs(v)).sum()) + 1
        print('    %-16s %.4f   rank %d of %d' % (r, v, rk, len(vals)))
    if len(nz) == 0:
        print('    none; every subcortical region loads on another motif')
    print('  wrote', os.path.basename(p))
print('\nall in', OUT)
