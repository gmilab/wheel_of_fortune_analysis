"""Static brain renders, reusing the lab's atlas-to-surface mapping.

Renders only what we need. Add a line to WANT to get more.
  (contrast, 'nmf'|'pca', index, label)
"""
import os
import matplotlib
matplotlib.use('Agg')
import numpy as np, pandas as pd, matplotlib.pyplot as plt
import nibabel as nib
from nilearn import datasets, plotting
from nilearn.surface import vol_to_surf
from sklearn.decomposition import PCA

D = '${WOF_WORK}/wof_revision/derivatives/nmf_rerun_Oct2026'
OUT = '${WOF_WORK}/wof_revision/derivatives/brain_renders'
ATLAS = '${WOF_SOURCE}/utilities/aal_v3/AAL3v1_1mm.nii.gz'
LABELS = '${WOF_SOURCE}/utilities/aal_v3/AAL3v1_1mm.nii.txt'

WANT = [
    ('high_spinner_low_spinner', 'nmf', 2, 'the motif the VS loads on'),
    ('high_spinner_low_spinner', 'nmf', 3, 'the fronto-motor beta motif'),
    ('low_win_lose',             'nmf', 2, 'the motif the VS loads on'),
    ('high_spinner_low_spinner', 'pca', 3, 'the amygdala/pulvinar component'),
]

os.makedirs(OUT, exist_ok=True)
atlas = nib.load(ATLAS)
lab = pd.read_csv(LABELS, sep=' ', header=None)
lab.rename(columns={2: 'indices', 1: 'labels'}, inplace=True)
base = atlas.get_fdata()
fs = datasets.fetch_surf_fsaverage('fsaverage')
checked = False


def fill(d):
    vol = np.zeros_like(base)
    miss = []
    for roi, val in d.items():
        idx = lab.loc[lab['labels'] == roi, 'indices'].values
        if len(idx) == 0:
            miss.append(roi); continue
        vol[base == int(idx[0])] = val
    return nib.Nifti1Image(vol, atlas.affine, atlas.header), miss


def render(img, title, cmap, path):
    global checked
    tl = vol_to_surf(img, fs.white_left)
    if not checked:
        tr = vol_to_surf(img, fs.white_right)
        print('hemisphere check: left %d of %d vertices non-zero, right %d of %d'
              % (int((np.abs(tl) > 0).sum()), len(tl),
                 int((np.abs(tr) > 0).sum()), len(tr)))
        checked = True
    vmax = float(np.nanmax(np.abs(tl))) or 1.0
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.6),
                           subplot_kw={'projection': '3d'})
    for a, view in zip(ax, ('lateral', 'medial')):
        plotting.plot_surf_stat_map(
            fs.infl_left, tl, hemi='left', view=view, cmap=cmap,
            threshold=1e-9, vmax=vmax, bg_map=fs.sulc_left, bg_on_data=True,
            darkness=0.5, colorbar=(view == 'medial'), axes=a, figure=fig)
        a.set_title(view, fontsize=8)
    fig.suptitle(title, fontsize=9, x=0.01, ha='left')
    fig.savefig(path, dpi=450, bbox_inches='tight')
    plt.close(fig)


for comp, kind, idx, note in WANT:
    if kind == 'nmf':
        w = pd.read_csv(os.path.join(D, comp,
                        'region_motif_weights_filtered.csv'), index_col=0)
        w.index = [str(i).replace('tfr_lmer_', '').replace('.csv', '')
                   for i in w.index]
        vals = w.iloc[:, idx - 1].to_dict()
        cmap, lbl = 'Reds', 'NMF Motif%d weights' % idx
        out = '%s/brain_%s_nmf_motif%d_wta.png' % (OUT, comp, idx)
    else:
        X = np.load(os.path.join(D, comp, 'X_signed.npy'))
        names = [n.replace('tfr_lmer_', '').replace('.csv', '')
                 for n in open(os.path.join(D, comp, 'roi_names.txt')
                               ).read().split('\n') if n]
        S = PCA(n_components=max(3, idx)).fit_transform(X)
        s = pd.Series(S[:, idx - 1], index=names)
        vals = s[[n for n in s.index if n != 'VS']].to_dict()
        cmap, lbl = 'RdBu_r', 'PCA PC%d loadings (signed)' % idx
        out = '%s/brain_%s_pca_pc%d.png' % (OUT, comp, idx)
    img, miss = fill(vals)
    if miss:
        print('  %s: %d names not in the atlas: %s' % (comp, len(miss), miss[:5]))
    render(img, '%s   %s   (%s)' % (comp, lbl, note), cmap, out)
    print('wrote', os.path.basename(out))
print('\nall in', OUT)
