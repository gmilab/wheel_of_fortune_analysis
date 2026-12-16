#%%
###########################################################################################################################################################################################
# Analyze ROI-wise LMER results to identify regions with significant differences and their timing
#
#
# Karim Mithani
# September 2025
###########################################################################################################################################################################################

import os
import numpy as np
import pandas as pd

import matplotlib.pyplot as plt
import seaborn as sns

import mne

from scipy.stats import ttest_ind, zscore, pearsonr, spearmanr
from pymer4.models import Lmer
from statsmodels.stats.multitest import multipletests
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA, NMF

import nibabel as nib
import scipy.ndimage
from seegloc.fuzzyquery_aal import lookup_aal_region
from nilearn import datasets, plotting
from nilearn.surface import vol_to_surf
from skimage.measure import label, regionprops

from tqdm import tqdm
import re
import io
import contextlib
from joblib import Parallel, delayed

# User-defined variables

lmer_results_dir = '${WOF_WORK}/wof_revision/derivatives/region_specific_tfr_lmers'
outdir = '${WOF_WORK}/wof_revision/derivatives/nmf_allregions_Oct2026'
# roi_specific_outdir = os.path.join(outdir_base, 'by_region_nolaterality')
# thalamus_lmer_results = pd.read_csv(os.path.join('${WOF_SOURCE}/thalamostriatal_network/analysis/thalamus_only', 'thalamus_lowfrequency_lmer_results.csv'))
vs_lmer_results_dir = '${WOF_WORK}/wof_revision/derivatives/vs_lmers' # Where VS LMER results are stored (will be added seperately)
replace_nacc_with_vs = True # If True, the atlas-defined N_Acc results will be replaced with those generated from manually identified contacts in the VS
cluster_using_significant_timeperiod = False # If True, only the time period specified in interested_significant_timeperiods will be used for clustering analysis
# cluster_uncorrected = False # If True, all rois will be included in clustering analysis, even if they have no significant clusters after correction
significant_tstat_threshold = 2
significant_time_threshold = 0 # The duration of contiguous significant values to be considered a real effect, in ms
Fs = 256 # Sampling frequency
interested_significant_timeperiods = {
    'high_win_lose': [-0.05, 0.2],
    'low_win_lose': [-0.05, 0.2],
    'high_win_low_win': [-0.05, 0.2],
    'high_lose_low_lose': [-0.05, 0.2],
    'high_spinner_low_spinner': [-0.2, 0.2]
}


interested_freqs = {
    'high_win_lose': [1, 8],
    'low_win_lose': [1, 8],
    'high_win_low_win': [1, 8],
    'high_lose_low_lose': [1, 8],
    'high_spinner_low_spinner': [19, 25]
}

# Based on inspection of PCA results:
n_motifs = {
    'high_win_lose': 3,
    'low_win_lose': 3,
    'high_win_low_win': 3,
    'high_lose_low_lose': 3,
    'high_spinner_low_spinner': 3
}


rois_to_exclude = [ # Excluded because of labelling error with AAL
    # 'Putamen_L',
    # 'Putamen_R',
    # 'Pallidum_L',
    # 'Pallidum_R',
    # 'Caudate_L',
    # 'Caudate_R',
    # 'N_Acc_L',
    # 'N_Acc_R',
    # 'Thal_IL_L',
    # 'Thal_IL_R',
    # 'Thal_MDm_L',
    # 'Thal_MDm_R',
    # 'Thal_PuA_L',
    # 'Thal_PuA_R',
    # 'Thal_PuL_L',
    # 'Thal_PuL_R',
    # 'Cingulate_Post_L'
]

comparisons = {
    'high_win_lose': ('high_win', 'high_lose'),
    'low_win_lose': ('low_win', 'low_lose'),
    'high_win_low_win': ('high_win', 'low_win'),
    'high_lose_low_lose': ('high_lose', 'low_lose'),
    'high_spinner_low_spinner': ('high_spinner', 'low_spinner')
    }

striatum_results = {'high_win_lose': '${WOF_SOURCE}/wof/analysis/all_contacts/aggregated_by_region/vs_results/high_lose_vs_high_win_striatum_tfr_lmer.csv',
                    'low_win_lose': '${WOF_SOURCE}/wof/analysis/all_contacts/aggregated_by_region/vs_results/low_lose_vs_low_win_striatum_tfr_lmer.csv',
                    'high_spinner_low_spinner': '${WOF_SOURCE}/wof/analysis/all_contacts/aggregated_by_region/vs_results/high_spinner_vs_low_spinner_striatum_tfr_lmer.csv',
                    'high_win_low_win': '${WOF_SOURCE}/wof/analysis/all_contacts/aggregated_by_region/vs_results/low_win_vs_high_win_striatum_tfr_lmer.csv',}

striatum_results_multiplier = {'high_win_lose': -1, # Multipliers used to account for directionality of comparisons
                               'low_win_lose': -1,
                               'high_spinner_low_spinner': 1,
                               'high_win_low_win': -1
}

if not os.path.exists(outdir):
    os.makedirs(outdir)

###########################################################################################################################################################################################
# Functions
###########################################################################################################################################################################################


def plot_3d_brain_inflated(plotting_df, outdir, prefix, weight_label='weight', symmetric_cmap=True, cmap='RdBu_r', threshold=0.01, vmax=None):
    '''
    Plot an inflated or skeletonized 3D brain using AAL regions and weights
    
    Parameters
    ----------
    plotting_df : pd.DataFrame
        DataFrame containing the following columns:
            - aal_region: AAL region name
            - weight: The weight to plot
            - loading_zscore: Weight of the connection between the two contacts
    subj_outdir : str
        Output directory for the plots
    prefix : str
        Prefix for the output files
        
    Returns
    -------
    None
    
    '''
 
    roi_names = plotting_df['aal_region']
    
    weights = plotting_df[weight_label].values
    
    # roi_names = [roi.split('_2')[0] + r oi.split('2')[-1] if '_2_' in roi else roi for roi in roi_names]

    # Load the atlas image
    atlas = nib.load('${WOF_SOURCE}/utilities/aal_v3/AAL3v1_1mm.nii.gz')
    atlas_labels = pd.read_csv('${WOF_SOURCE}/utilities/aal_v3/AAL3v1_1mm.nii.txt', sep=' ', header=None)
    atlas_labels.rename(columns={2: 'indices', 1: 'labels'}, inplace=True)
    atlas_labels = atlas_labels.drop(0, axis=1)
    atlas_data = atlas.get_fdata()

    # Find specific ROIs in the atlas
    # roi_indices = np.array([atlas_labels['indices'][atlas_labels['labels'].index(name)] for name in roi_names], dtype=int)
    roi_indices = [atlas_labels.loc[atlas_labels['labels'] == roi, 'indices'].values for roi in roi_names]

    # Set the values of atlas data not in the roi_indices array to 0
    for val in np.unique((atlas_data)):
        if val not in roi_indices:
            atlas_data[atlas_data == val] = 0

    for ri, roi_index in enumerate(roi_indices):
        if len(roi_index) == 0:
            continue
        aal_label = atlas_labels.loc[atlas_labels['indices'].values == roi_index, 'labels'].values[0]
        value = weights[ri]
        atlas_data[atlas_data == int(roi_index)] = value

    # # Assign a common vmax for all the plots
    # vmax = np.max(np.abs(loadings))

    new_atlas = nib.Nifti1Image(atlas_data, atlas.affine, atlas.header)
    big_fsaverage = datasets.fetch_surf_fsaverage('fsaverage')
    big_texture = vol_to_surf(new_atlas, big_fsaverage.white_right)
    # big_texture = np.round(big_texture)
    plot = plotting.view_surf(big_fsaverage.white_right, big_texture, cmap=cmap, bg_map=big_fsaverage.sulc_right, threshold=threshold, symmetric_cmap=symmetric_cmap, vmax=vmax)
    plot.save_as_html(os.path.join(outdir, f'{prefix}_right.html'))

    new_atlas = nib.Nifti1Image(atlas_data, atlas.affine, atlas.header)
    big_fsaverage = datasets.fetch_surf_fsaverage('fsaverage')
    big_texture = vol_to_surf(new_atlas, big_fsaverage.white_left)
    # big_texture = np.round(big_texture)
    plot = plotting.view_surf(big_fsaverage.white_left, big_texture, cmap=cmap, bg_map=big_fsaverage.sulc_left, threshold=threshold, symmetric_cmap=symmetric_cmap, vmax=vmax)
    plot.save_as_html(os.path.join(outdir, f'{prefix}_left.html'))

def plot_motif(m, mot_plotting_dir, vmax=0.003):
    plt.figure(figsize=(10,4), dpi=300)
    plt.subplot(1,2,1)
    plt.imshow(H_pos[m], aspect='auto', origin='lower', cmap='RdBu_r', vmin=-vmax, vmax=vmax)
    # plt.gca().invert_yaxis()
    plt.axvline(H_pos.shape[2]/2, color='k', linestyle='--', linewidth=2)
    plt.title(f'Motif {m+1}: INCREASE'); plt.xlabel('Time'); plt.ylabel('Freq')
    plt.colorbar()
    plt.subplot(1,2,2)
    plt.imshow(H_neg[m], aspect='auto', origin='lower', cmap='RdBu', vmin=-vmax, vmax=vmax)
    plt.axvline(H_neg.shape[2]/2, color='k', linestyle='--', linewidth=2)
    # plt.gca().invert_yaxis()
    plt.title(f'Motif {m+1}: DECREASE'); plt.xlabel('Time'); plt.ylabel('Freq')
    plt.colorbar()
    plt.tight_layout()
    plt.savefig(os.path.join(mot_plotting_dir, f'motif{m+1}_heatmap.png'))
    plt.close()
    
    # Also combine into one plot
    H_combined = H_pos[m] - H_neg[m]
    plt.figure(figsize=(6,4), dpi=300)
    plt.imshow(H_combined, aspect='auto', origin='lower', cmap='RdBu_r', vmin=-vmax, vmax=vmax)
    plt.axvline(H_combined.shape[1]/2, color='k', linestyle='--', linewidth=2)
    plt.title(f'Motif {m+1}: Combined'); plt.xlabel('Time'); plt.ylabel('Freq')
    plt.colorbar()
    plt.tight_layout()
    plt.savefig(os.path.join(mot_plotting_dir, f'motif{m+1}_heatmap_combined.png'))
    plt.close()

#%%
###########################################################################################################################################################################################
# Main
###########################################################################################################################################################################################

for comparison in comparisons.keys():
    # if comparison != 'high_lose_low_lose':
    #     continue
    
    comparison_outdir = os.path.join(outdir, comparison)
    if not os.path.exists(comparison_outdir):
        os.makedirs(comparison_outdir)
    
    comparison_plotting_dir = os.path.join(comparison_outdir, 'significant_plots')
    if not os.path.exists(comparison_plotting_dir):
        os.makedirs(comparison_plotting_dir)
    
    comparison_plotting_dir_thresholded = os.path.join(comparison_plotting_dir, 'thresholded')
    if not os.path.exists(comparison_plotting_dir_thresholded):
        os.makedirs(comparison_plotting_dir_thresholded)
    comparison_plotting_dir_unthresholded = os.path.join(comparison_plotting_dir, 'unthresholded')
    if not os.path.exists(comparison_plotting_dir_unthresholded):
        os.makedirs(comparison_plotting_dir_unthresholded)

    comparison_brainplots_dir = os.path.join(comparison_outdir, 'brain_plots')
    if not os.path.exists(comparison_brainplots_dir):
        os.makedirs(comparison_brainplots_dir)
    
    interested_significant_timeperiod = interested_significant_timeperiods[comparison]
    
    comparison_interested_freqs = interested_freqs[comparison]
    
    comparison_significant_df = []
    
    comparison_lmer_dir = os.path.join(lmer_results_dir, comparison)
    if not os.path.exists(comparison_lmer_dir):
        print('@'*20)
        print(f'No LMER results found for {comparison}! Please make sure you specify the correct comparison and ensure LMERs have been generated.')
        print('@'*20)
        continue
    
    rois = os.listdir(comparison_lmer_dir)
    
    tfrs_for_clustering = {}
    tfrs_for_clustering_binarized = {} # Save for later clustering analyses
    for roi in tqdm(rois):
        roi_tfr = pd.read_csv(os.path.join(comparison_lmer_dir, roi))
        
        # FDR correct
        roi_tfr['p_corrected'] = multipletests(roi_tfr['pval'], method='fdr_bh')[1]
        roi_tfr['significant'] = multipletests(roi_tfr['pval'], method='fdr_bh')[0]
        orig_df = roi_tfr.copy()
        roi_tfr.loc[roi_tfr['significant']==False, 'tstat'] = 0
        
        if True:  # all regions, significance screen removed
            # # # Plot original DF, followed by a mask, followed by significant regions only
            # mask_df = orig_df.copy()
            # orig_df = orig_df.pivot(index='freq', columns='time', values='tstat')
            # mask_df.loc[mask_df['significant']==True, 'tstat'] = 0
            # mask_df.loc[mask_df['significant']==False, 'tstat'] = 1
            # mask_df = mask_df.pivot(index='freq', columns='time', values='tstat')
            
            plotting_df = roi_tfr.copy().pivot(index='freq', columns='time', values='tstat')
            # # Let's plot using plt.imshow instead so that we can plot a mask over top too
            # plt.figure(figsize=(10, 5))
            # plt.imshow(orig_df, aspect='auto', cmap='RdBu_r', vmin=-5, vmax=5)
            # plt.imshow(mask_df, aspect='auto', cmap='Greys', alpha=0.5)
            # plt.imshow(plotting_df, aspect='auto', cmap='RdBu_r', vmin=-5, vmax=5)
            sns.heatmap(plotting_df, cmap='RdBu_r', center=0).invert_yaxis()
            plt.axvline(len(plotting_df.columns)/2, color='k', linestyle='--', linewidth=2)
            plt.title(f'{roi} {comparison}')
            plt.tight_layout()
            plt.savefig(os.path.join(comparison_plotting_dir_thresholded, f'{roi}_tfr_significant.png'))
            plt.close()
            
            # Also plot the unthresholded map
            orig_plotting_df = orig_df.copy().pivot(index='freq', columns='time', values='tstat')
            plt.figure(figsize=(10, 8), dpi=300)
            sns.heatmap(orig_plotting_df, cmap='RdBu_r', center=0).invert_yaxis()
            plt.axvline(len(orig_plotting_df.columns)/2, color='k', linestyle='--', linewidth=2)
            plt.title(f'{roi} {comparison} (unthresholded)')
            plt.tight_layout()
            plt.savefig(os.path.join(comparison_plotting_dir_unthresholded, f'{roi}_tfr_unthresholded.png'))
            plt.close()
            
            # # For publication NMF methods figure, also split into positive and negative tstats
            # pos_plotting_df = orig_df[orig_df['tstat']>0].copy().pivot(index='freq', columns='time', values='tstat')
            # neg_plotting_df = orig_df[orig_df['tstat']<0].copy().pivot(index='freq', columns='time', values='tstat')
            # plt.figure(figsize=(12, 6), dpi=300)
            # plt.subplot(1, 2, 1)
            # sns.heatmap(pos_plotting_df, cmap='Reds').invert_yaxis()
            # plt.axvline(len(pos_plotting_df.columns)/2, color='k', linestyle='--', linewidth=2)
            # plt.title(f'{roi} {comparison} (positive tstats)')
            # plt.subplot(1, 2, 2)
            # sns.heatmap(neg_plotting_df, cmap='Blues_r').invert_yaxis()
            # plt.axvline(len(neg_plotting_df.columns)/2, color='k', linestyle='--', linewidth=2)
            # plt.title(f'{roi} {comparison} (negative tstats)')
            # plt.tight_layout()
            # plt.show()
            
            # interested_timeperiod_columns = [col for col in plotting_df.columns if col > interested_significant_timeperiod[0] and col < interested_significant_timeperiod[1]]
            # plotting_df_trimmed = plotting_df[interested_timeperiod_columns].copy()
            
            labeled_array, num_features = label(plotting_df.values!=0, return_num=True)
            props = regionprops(labeled_array)
            cluster_sizes = [np.sum(labeled_array == prop.label) for prop in props]
            cluster_features = []
            for propidx, prop in enumerate(props):
                prop_frequencies = np.unique(prop.coords[:, 0])
                prop_min_frequency = np.min(prop_frequencies)
                prop_max_frequency = np.max(prop_frequencies)
                prop_timeidxs = np.unique(prop.coords[:, 1])
                prop_times = plotting_df.columns[prop_timeidxs]
                prop_min_time = np.min(prop_times)
                prop_max_time = np.max(prop_times)
                prop_tstats = plotting_df.values[prop.coords[:, 0], prop.coords[:, 1]]
                cluster_features.append({
                    'roi': roi,
                    'cluster_idx': propidx,
                    'min_frequency': prop_min_frequency,
                    'max_frequency': prop_max_frequency,
                    'prop_min_time': prop_min_time,
                    'prop_max_time': prop_max_time,
                    'prop_duration_seconds': prop_max_time - prop_min_time,
                    'mean_tstat': np.mean(prop_tstats),
                    'max_absolute_tstat': np.max(np.abs(prop_tstats)),
                    'all_frequencies': prop_frequencies,
                    'all_times': prop_times,
                    'all_tstats': prop_tstats
                })

            if cluster_using_significant_timeperiod:
                binarized_roi_tfr_tstat = np.sign(roi_tfr[(roi_tfr['time']>=interested_significant_timeperiod[0]) & (roi_tfr['time']<=interested_significant_timeperiod[1])]['tstat'].values)
                tfrs_for_clustering[roi] = orig_df[(orig_df['time']>=interested_significant_timeperiod[0]) & (orig_df['time']<=interested_significant_timeperiod[1])]['tstat'].values
            else:
                binarized_roi_tfr_tstat = np.sign(roi_tfr['tstat'].values)
                tfrs_for_clustering[roi] = orig_df['tstat'].values
            
            tfrs_for_clustering_binarized[roi] = binarized_roi_tfr_tstat
        roi_df = pd.DataFrame(cluster_features)
        roi_df['comparison'] = comparison
        comparison_significant_df.append(roi_df)
        # if cluster_uncorrected: # Include all rois for clusteirng analysis if requested
        #     binarized_roi_tfr_tstat = np.sign(roi_tfr['tstat'].values)
        #     tfrs_for_clustering[roi] = orig_df['tstat'].values
        #     tfrs_for_clustering_binarized[roi] = binarized_roi_tfr_tstat
        
    comparison_significant_df = pd.concat(comparison_significant_df)
    comparison_significant_df['aal_region'] = comparison_significant_df['roi'].apply(lambda x: x.split('tfr_lmer_')[1].split('.csv')[0])
    comparison_significant_df.to_csv(os.path.join(comparison_outdir, 'all_significant_clusters.csv'))
    
    # Load and merge striatum results if applicable
    vs_comparison_fname = os.path.join(vs_lmer_results_dir, f'tfr_lmer_{comparison}.csv')
    if not os.path.exists(vs_comparison_fname):
        raise FileNotFoundError(f'VS LMER results not found for {comparison} at {vs_comparison_fname}. Please ensure the file exists.')
    vs_comparison_results = pd.read_csv(vs_comparison_fname)
    vs_comparison_results['pval_corrected'] = multipletests(vs_comparison_results['pval'], method='fdr_bh')[1]
    vs_comparison_results['significant'] = multipletests(vs_comparison_results['pval'], method='fdr_bh')[0]
    
    # Trim time to match roi_tfr
    if cluster_using_significant_timeperiod:
        vs_comparison_results = vs_comparison_results[(vs_comparison_results['time']>=interested_significant_timeperiod[0]) & (vs_comparison_results['time']<=interested_significant_timeperiod[1])].reset_index(drop=True)
    else:
        vs_comparison_results = vs_comparison_results[(vs_comparison_results['time']>=roi_tfr['time'].min()) & (vs_comparison_results['time']<=roi_tfr['time'].max())].reset_index(drop=True)
    
    plotting_df = vs_comparison_results.pivot(index='freq', columns='time', values='tstat')
    plt.figure(figsize=(10, 8), dpi=300)
    sns.heatmap(plotting_df, cmap='RdBu_r', center=0).invert_yaxis()
    plt.axvline(len(plotting_df.columns)/2, color='k', linestyle='--', linewidth=2)
    plt.title(f'VS {comparison} (unthresholded)')
    plt.tight_layout()
    plt.savefig(os.path.join(comparison_plotting_dir_unthresholded, f'VS_{comparison}_tfr_unthresholded.png'))
    plt.close()
    
    tfrs_for_clustering['tfr_lmer_VS.csv'] = vs_comparison_results['tstat'].values
    binarized_vs_tfr_tstat = np.sign(vs_comparison_results['tstat'].values)
    tfrs_for_clustering_binarized['tfr_lmer_VS.csv'] = binarized_vs_tfr_tstat
    
    # Retain only clusters within the interested timeperiod
    comparison_significant_df_trimmed = comparison_significant_df.copy()
    comparison_significant_df_trimmed = comparison_significant_df_trimmed[(comparison_significant_df_trimmed['prop_max_time']>=interested_significant_timeperiod[0]) & (comparison_significant_df_trimmed['prop_min_time']<=interested_significant_timeperiod[1])].reset_index(drop=True)
    # Retain only clusters that include low-frequency activity
    comparison_significant_df_trimmed = comparison_significant_df_trimmed[(comparison_significant_df_trimmed['max_frequency']>=comparison_interested_freqs[0]) & (comparison_significant_df_trimmed['min_frequency']<=comparison_interested_freqs[1])].reset_index(drop=True)
    comparison_significant_df_trimmed = comparison_significant_df_trimmed.loc[comparison_significant_df_trimmed.groupby("roi")["prop_duration_seconds"].idxmax()].reset_index(drop=True)
    comparison_significant_df_trimmed['tstat_weighted_by_duration'] = comparison_significant_df_trimmed['mean_tstat'] * comparison_significant_df_trimmed['prop_duration_seconds']
    
    # Plot on 3D brain
    plot_3d_brain_inflated(plotting_df=comparison_significant_df_trimmed, weight_label='mean_tstat', outdir=comparison_brainplots_dir, prefix='trimmed_clusters_tstat',
                           symmetric_cmap=True, cmap='RdBu_r', threshold=1)
    plot_3d_brain_inflated(plotting_df=comparison_significant_df_trimmed, weight_label='tstat_weighted_by_duration', outdir=comparison_brainplots_dir, prefix='trimmed_clusters_tsat_weightedByDuration',
                           symmetric_cmap=True, cmap='RdBu_r', threshold=0.5)
    
    #%% Dimensionality reduction and clustering
    use_binarized_for_clustering = False
    if use_binarized_for_clustering:
        X = np.array(list(tfrs_for_clustering_binarized.values()))
    else:
        X = np.array(list(tfrs_for_clustering.values()))
        X = StandardScaler().fit_transform(X)
        
    roi_names = list(tfrs_for_clustering_binarized.keys())
    
    # Perform PCA
    pca = PCA(n_components=20)
    X_pca = pca.fit_transform(X)
    print(f'Explained variance by PCA components: {pca.explained_variance_ratio_}')
    pca_df = pd.DataFrame(X_pca, index=roi_names, columns=[f'PC{i+1}' for i in range(X_pca.shape[1])])
    plt.figure(figsize=(10, 5))
    plt.plot(np.cumsum(pca.explained_variance_ratio_)*100, marker='o')
    plt.xlabel('Number of PCA components')
    plt.ylabel('Cumulative explained variance (%)')
    plt.title(f'PCA Explained Variance for {comparison}')
    plt.grid()
    plt.savefig(os.path.join(comparison_outdir, 'pca_cumulative_explained_variance.png'))
    plt.close()
    
    # Scree plot
    plt.figure(figsize=(10, 5))
    plt.bar(range(1, len(pca.explained_variance_ratio_)+1), pca.explained_variance_ratio_*100)
    plt.plot(range(1, len(pca.explained_variance_ratio_)+1), pca.explained_variance_ratio_*100, marker='o', color='red')
    plt.xlabel('PCA Component')
    plt.ylabel('Explained Variance (%)')
    plt.title(f'PCA Scree Plot for {comparison}')
    plt.grid()
    plt.tight_layout()
    # plt.show()
    plt.savefig(os.path.join(comparison_outdir, 'pca_explained_variance.png'))
    plt.close()
    
    #%% NMF
    # X: (n_regions=40, n_features=20520) with values in {-1,0,1}
    # roi_names: length 40
    # time_bins, freq_bins: for reshaping (e.g., 20520 = n_time * n_freq)
    n_regions, n_feat = X.shape
    if cluster_using_significant_timeperiod:
        n_freq, n_time = roi_tfr[(roi_tfr['time']>=interested_significant_timeperiod[0]) & (roi_tfr['time']<=interested_significant_timeperiod[1])]['time'].nunique(), roi_tfr['freq'].nunique()
    else:
        n_freq, n_time = roi_tfr['time'].nunique(), roi_tfr['freq'].nunique()

    # Build nonnegative two-channel features
    # X_pos = (X >= 0).astype(float)
    # X_pos = (X > 0).astype(float)
    # X_neg = (X < 0).astype(float)
    X_pos = np.where(X>0, X, 0)
    X_neg = np.where(X<0, -X, 0)
    X_nn  = np.concatenate([X_pos, X_neg], axis=1)  # shape: (40, 41040)

    # Optional: row-normalize so NMF (esp. KL) behaves nicely on binary data
    row_sums = X_nn.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1.0
    X_nn = X_nn / row_sums

    # save the exact factorization input for the motif-contribution analysis
    np.save(os.path.join(comparison_outdir, 'X_nn.npy'), X_nn)
    with open(os.path.join(comparison_outdir, 'roi_names.txt'), 'w') as fh:
        fh.write('\n'.join(str(r) for r in roi_names))
    print('[saved] X_nn', X_nn.shape, 'rois', len(roi_names))

    # NMF config: KL loss often works well on sparse/binary-like data
    k = n_motifs[comparison]
    nmf = NMF(
        n_components=k,
        init='nndsvda',            # better start than 'random' for sparse data
        beta_loss='kullback-leibler',
        solver='mu',
        max_iter=3000,
        random_state=0,
    )

    W = nmf.fit_transform(X_nn)   # (40 × k) region weights
    H = nmf.components_           # (k × 41040) motif maps (two-channel)

    # Split H back into pos/neg channels and reshape to (time × freq)
    H_pos = H[:, :n_feat].reshape(k, n_time, n_freq)
    H_neg = H[:, n_feat:].reshape(k, n_time, n_freq)

    W_df = pd.DataFrame(W, index=roi_names, columns=[f'Motif{i+1}' for i in range(k)])
    pd.options.display.float_format = '{:.4f}'.format
    W_df_orig = W_df.copy()
    
    if replace_nacc_with_vs:
        if 'tfr_lmer_N_Acc_L.csv' in W_df.index: 
            W_df[W_df.index=='tfr_lmer_N_Acc_L.csv'] = W_df[W_df.index=='tfr_lmer_VS.csv'].values
        else:
            W_df.loc['tfr_lmer_N_Acc_L.csv'] = W_df.loc['tfr_lmer_VS.csv'].values    
        # Drop VS row
        W_df = W_df[W_df.index!='tfr_lmer_VS.csv']
    
    # Save the full substituted weights before thresholding
    W_df.to_csv(os.path.join(comparison_outdir,
                             'region_motif_weights_substituted.csv'))
    # Keep only the highest motif for each region (as in the submitted figure)
    W_df = W_df.apply(lambda x: np.where(x==x.max(), x, 0), axis=1, result_type='expand')
    W_df.columns = [f'Motif{i+1}' for i in range(k)]
    
    #%%
    mot_plotting_dir = os.path.join(comparison_brainplots_dir, 'motifs')
    if not os.path.exists(mot_plotting_dir):
        os.makedirs(mot_plotting_dir)
    # Empty the directory first
    for f in os.listdir(mot_plotting_dir):
        if os.path.isfile(os.path.join(mot_plotting_dir, f)):
            os.remove(os.path.join(mot_plotting_dir, f))
    for mot in range(k):
        plot_motif(mot, mot_plotting_dir, vmax=0.003)
        # Plot 3d brain plot as well
        mot_df = W_df[[f'Motif{mot+1}']].copy()
        mot_df.reset_index(inplace=True)
        mot_df.rename(columns={'index': 'roi', f'Motif{mot+1}': 'weight'}, inplace=True)
        mot_df['aal_region'] = mot_df['roi'].apply(lambda x: x.split('tfr_lmer_')[1].split('.csv')[0])
        # Scale up weights for better visualization
        mot_df['weight'] = mot_df['weight'] * 10
        # # FOR NON-MUTUALLY EXCLUSIVE MODE ONLY:
        # # Include only regions with weight > 0.1
        # mot_df = mot_df[mot_df['weight']>0.1].reset_index(drop=True)
        # mot_df.loc[mot_df['weight']<0.1, 'weight'] = 0
        plot_3d_brain_inflated(plotting_df=mot_df, weight_label='weight', outdir=mot_plotting_dir, prefix=f'motif{mot+1}',
                               symmetric_cmap=False, cmap='hot', threshold=0.01, vmax=0.7)
    
    np.save(os.path.join(comparison_outdir, 'H_pos.npy'), H_pos)
    np.save(os.path.join(comparison_outdir, 'H_neg.npy'), H_neg)
    
    W_df.to_csv(os.path.join(comparison_outdir, 'region_motif_weights_filtered.csv'))
    W_df_orig.to_csv(os.path.join(comparison_outdir, 'region_motif_weights.csv'))