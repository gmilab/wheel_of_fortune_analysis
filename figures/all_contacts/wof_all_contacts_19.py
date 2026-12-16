#%%
##########################################################################################################################################################
# Extract WOF data for all intracranial contacts
#
#
# Karim Mithani
# June 2025
##########################################################################################################################################################

import os
import numpy as np
import pandas as pd

import matplotlib.pyplot as plt
import seaborn as sns

from scipy.stats import ttest_ind, zscore
from statsmodels.stats.multitest import multipletests
import scipy.ndimage

import mne

import nibabel as nib

from tqdm import tqdm
import re

# User-defined variables
processed_path = '${WOF_SOURCE}/wof/analysis/subject_specific' # Where processed subject-specific rawdata are stored
outdir = '${WOF_WORK}/wof_revision/derivatives/all_contacts'
labels_dir = '${WOF_SOURCE}/seeg/labels'
target_sfreq = 256
interested_timeperiod = [-1, 1.0]
overwrite = False # If True, will overwrite existing files
SKIP_STATS = True # per-channel stats are not needed for the AAL/NMF chain

mni_path = '/usr/local/fsl/data/standard/MNI152_T1_1mm_brain.nii.gz'
sphere_radius = 10

comparisons = [('high_win', 'high_lose'),
               ('low_win', 'low_lose'),
               ('high_win', 'low_win'),
               ('high_lose', 'low_lose'),
               ('high_spinner', 'low_spinner')]

if not os.path.exists(outdir):
    os.makedirs(outdir)

##########################################################################################################################################################
# Functions
##########################################################################################################################################################

def convert_labels_to_bipolar(labels, return_as_df=False):
    '''
    Given labels of SEEG channels, convert them to bipolar.
    
    Parameters
    ----------
    labels : list
        List of channel labels.
    return_as_df : bool, optional
        If True, return the bipolar pairs as a DataFrame. Default is False.
        
    Returns
    -------
    transformed : list or DataFrame
        List of bipolar pairs. If return_as_df is True, the output is a DataFrame with columns 'ch1' and '
        ch2'.
    
    '''
    
    label_set = set(labels)
    transformed = []

    for s in labels:
        match = re.match(r"^(.*?)(\d+)$", s)
        if match:
            prefix, num = match.groups()
            num = int(num)
            ch1 = f"{prefix}{num}"
            ch2 = f"{prefix}{num + 1}"
            if ch1 in label_set and ch2 in label_set:
                if return_as_df:
                    transformed.append({'ch1': ch1, 'ch2': ch2})
                else:
                    transformed.append(f"{ch1}-{ch2}")

    if return_as_df:
        return pd.DataFrame(transformed)
    return transformed

def count_contiguous(tidxs):
    if len(tidxs) == 0:
        return 0
    tidxs = sorted(tidxs)
    max_count = count = 1
    for i in range(1, len(tidxs)):
        if tidxs[i] == tidxs[i-1] + 1:
            count += 1
            max_count = max(max_count, count)
        else:
            count = 1
    return max_count

def generate_volumetric(img_df, template_img_path=mni_path, weight_colname='weight', smoothing_kernel=None, sphere_radius=sphere_radius, return_img=True, aggregate_mode='sum'):
    
    '''
    Generate a volumetric mask from a dataframe containing MNI coordinates and weights
    
    Parameters
    ----------
    img_df: DataFrame containing MNI coordinates and weights
    template_img_path: Path to the template image
    weight_colname: Name of the column containing the weights
    smoothing_kernel: Sigma of the Gaussian kernel used for smoothing
    sphere_radius: Radius of the sphere around each coordinate
    return_img: Return the mask as a Nifti1Image object
    aggregate_mode: 'mean' or 'sum'
    
    Returns
    ----------
    mask_img: Numpy array or Nifti1Image object
    
    '''
    
    template_img = nib.load(template_img_path)
    affine = template_img.affine
    mask_img = np.zeros_like(template_img.get_fdata())
    count_img = np.zeros_like(mask_img)
    voxel_indices = []
    voxel_weights = []
    for rowidx, row in img_df.iterrows():
        ch_coord = np.array([row['mni_x'], row['mni_y'], row['mni_z']])
        if np.isnan(ch_coord).any():
            continue
        ch_coord_homogeneous = np.append(ch_coord, 1)
        voxel_index = np.dot(np.linalg.inv(affine), ch_coord_homogeneous)[:3].astype(int)
        voxel_indices.append(voxel_index)
        voxel_weights.append(row[weight_colname])
    voxel_indices = np.array(voxel_indices)
    for idx, (x, y, z) in enumerate(voxel_indices):
        for i in range(-sphere_radius, sphere_radius):
            for j in range(-sphere_radius, sphere_radius):
                for k in range(-sphere_radius, sphere_radius):
                    if np.sqrt(i**2 + j**2 + k**2) <= sphere_radius:
                        mask_img[x+i, y+j, z+k] += voxel_weights[idx]
                        count_img[x+i, y+j, z+k] += 1
    if smoothing_kernel is not None:
        mask_img = scipy.ndimage.gaussian_filter(mask_img, sigma=smoothing_kernel)
    
    if aggregate_mode == 'mean':
        mask_img = mask_img / count_img
        # Convert NaNs to 0
        mask_img[np.isnan(mask_img)] = 0
    elif aggregate_mode == 'sum':
        pass
    else:
        raise ValueError('aggregate_mode must be either "mean" or "sum"')
    
    if not return_img: # Return the mask as a numpy array
        return mask_img
    else:
        mask_img = nib.Nifti1Image(mask_img, affine)
        return mask_img

#%%
##########################################################################################################################################################
# Main
##########################################################################################################################################################

subject_specific_outdir = os.path.join(outdir, 'subject_specific')
if not os.path.exists(subject_specific_outdir):
    os.makedirs(subject_specific_outdir)
    
subjects = SUBJECTS
import sys as _sys
import os as _os, sys as _sys
_r = _os.path.dirname(_os.path.abspath(__file__))
while not _os.path.exists(_os.path.join(_r, 'config.py')) \
        and _r != _os.path.dirname(_r):
    _r = _os.path.dirname(_r)
_sys.path.insert(0, _r)
from config import SUBJECTS, EXAMPLE_SUBJECT

if len(_sys.argv) > 1:
    subjects = [s for s in subjects
                if any(a in s for a in _sys.argv[1:])]
    print('[filter] running only: %s' % subjects)
print('[subjects] %d to process' % len(subjects))

for subj in subjects:

    processed_data_path = os.path.join(processed_path, subj)
    if not os.path.exists(processed_data_path):
        print(f'Processed data for {subj} not found, skipping...')
        continue
    
    # Set up directories
    subj_outdir = os.path.join(subject_specific_outdir, subj)
    if not os.path.exists(subj_outdir):
        os.makedirs(subj_outdir)
    
    # if os.path.exists(os.path.join(subj_outdir, 'raw_extraction_complete.txt')) and not overwrite:
    #     print(f'Subject {subj} already processed, skipping...')
    #     continue
    
    print(f'Processing subject {subj}')
    
    # Load the subject's labels
    subj_labels_fname = os.path.join(labels_dir, f'{subj}.labels.csv')
    if not os.path.exists(subj_labels_fname):
        print(f'Labels for {subj} not found, skipping...')
        continue
    subj_labels = pd.read_csv(subj_labels_fname)
    subj_labels = subj_labels[subj_labels['Type'] == 'SEEG']
    subj_labels = convert_labels_to_bipolar(subj_labels['Label'].tolist())
    
    # Load the processed data for this subject
    sessions = sorted(x for x in os.listdir(processed_data_path)
                      if 'day' in x)[:1]
    print('[session] %s -> %s' % (subj, sessions))
    for sess in sessions:
        sess_path = os.path.join(processed_data_path, sess)
        sess_outdir = os.path.join(subj_outdir, sess)
        if not os.path.exists(sess_outdir):
            os.makedirs(sess_outdir)
        
        evoked_stats_outname = os.path.join(sess_outdir, f'{subj}_{sess}_evoked_stats.csv')
        lowfreq_stats_outname = os.path.join(sess_outdir, f'{subj}_{sess}_lowfreq_stats.csv')
        beta_stats_outname = os.path.join(sess_outdir, f'{subj}_{sess}_beta_stats.csv')
        if os.path.exists(evoked_stats_outname) and os.path.exists(lowfreq_stats_outname) and os.path.exists(beta_stats_outname) and not overwrite:
            print(f'Statistics for session {sess} of subject {subj} already computed, skipping...')
            continue
            
        # if os.path.exists(os.path.join(sess_outdir, f'{subj}_{sess}-epo.fif')) and not overwrite:
        #     print(f'Session {sess} for subject {subj} already processed, skipping...')
        #     continue
        
        if not os.path.exists(os.path.join(sess_outdir, f'{subj}_{sess}-epo.fif')) or overwrite:
            print(f'Processing session {sess} for subject {subj}')
            sess_raw_fname = os.path.join(
                sess_path, f'{subj}_{sess}_wof_annotated-raw.fif')
            if not os.path.exists(sess_raw_fname):
                print(f'Raw data for session {sess} of subject {subj} not found, skipping...')
                continue
            raw = mne.io.read_raw_fif(sess_raw_fname, preload=True)
            
            # Account for the fact that raw data is processed as bipolar
            chs_to_keep = [x for x in raw.ch_names if x in subj_labels]
            raw.pick(chs_to_keep)
            
            # Normalize data
            raw._data = zscore(raw._data, axis=1, ddof=1)
            
            # Downsample
            raw.resample(sfreq=target_sfreq, npad='auto')
            
            # Filter
            raw_lowfreq = raw.copy().filter(1, 8, verbose=False)
            raw_lowfreq_ae = raw_lowfreq.apply_hilbert(envelope=True)
            raw_beta = raw.copy().filter(19, 25, verbose=False)
            raw_beta_ae = raw_beta.apply_hilbert(envelope=True)

            # Epoch the data
            events, event_id = mne.events_from_annotations(raw)
            epochs = mne.Epochs(raw, events, event_id=event_id, tmin=interested_timeperiod[0], tmax=interested_timeperiod[1], baseline=None, preload=True)
            epochs_lowfreq = mne.Epochs(raw_lowfreq_ae, events, event_id=event_id, tmin=interested_timeperiod[0], tmax=interested_timeperiod[1], baseline=None, preload=True)
            epochs_beta = mne.Epochs(raw_beta_ae, events, event_id=event_id, tmin=interested_timeperiod[0], tmax=interested_timeperiod[1], baseline=None, preload=True)
            # Normalize each epoch
            epochs._data = zscore(epochs._data, axis=2, ddof=1)
            epochs_lowfreq._data = zscore(epochs_lowfreq._data, axis=2, ddof=1)
            epochs_beta._data = zscore(epochs_beta._data, axis=2, ddof=1)

            # # Extract as .csv
            # epochs_df = epochs.to_data_frame()
            # epochs_df['subject'] = subj
            # epochs_df['session'] = sess
            # epochs_df['risk'] = epochs_df['condition'].apply(lambda x: x.split('_')[0])
            # # epochs_df['outcome'] = epochs_df['condition'].apply(lambda x: x.split('_')[1])
            # epochs_df['action'] = epochs_df['condition'].apply(lambda x: x.split('_')[1])
            
            # Save objects and dataframe
            raw.save(os.path.join(sess_outdir, f'{subj}_{sess}_raw.fif'), overwrite=True)
            epochs.save(os.path.join(sess_outdir, f'{subj}_{sess}-epo.fif'), overwrite=True)
            epochs_lowfreq.save(os.path.join(sess_outdir, f'{subj}_{sess}_lowfreq-epo.fif'), overwrite=True)
            epochs_beta.save(os.path.join(sess_outdir, f'{subj}_{sess}_beta-epo.fif'), overwrite=True)
            # epochs_df.to_csv(os.path.join(sess_outdir, f'{subj}_{sess}_epochs.csv'), index=False)
        else:
            print(f'Session {sess} for subject {subj} already processed, loading...')
            epochs = mne.read_epochs(os.path.join(sess_outdir, f'{subj}_{sess}-epo.fif'), preload=True)
            epochs_lowfreq = mne.read_epochs(os.path.join(sess_outdir, f'{subj}_{sess}_lowfreq-epo.fif'), preload=True)
            epochs_beta = mne.read_epochs(os.path.join(sess_outdir, f'{subj}_{sess}_beta-epo.fif'), preload=True)
        
        # For each channel, perform t-tests of evoked response for each comparison
        sess_plotting_dir = os.path.join(sess_outdir, 'plots')
        if not os.path.exists(sess_plotting_dir):
            os.makedirs(sess_plotting_dir)
        
        evoked_plotting_dir = os.path.join(sess_plotting_dir, 'evoked_plots')
        if not os.path.exists(evoked_plotting_dir):
            os.makedirs(evoked_plotting_dir)
        
        lowfreq_plotting_dir = os.path.join(sess_plotting_dir, 'lowfreq_plots')
        if not os.path.exists(lowfreq_plotting_dir):
            os.makedirs(lowfreq_plotting_dir)
            
        beta_plotting_dir = os.path.join(sess_plotting_dir, 'beta_plots')
        if not os.path.exists(beta_plotting_dir):
            os.makedirs(beta_plotting_dir)
            
            
        evoked_stats_list = []
        lowfreq_stats_list = []
        beta_stats_list = []
        if SKIP_STATS:
            print('[skip] per-channel stats for %s %s' % (subj, sess))
            continue
        for ch in tqdm(epochs.ch_names, desc='Computing stats'):
            ch_data = epochs.copy().pick(ch).to_data_frame()
            ch_data_lowfreq = epochs_lowfreq.copy().pick(ch).to_data_frame()
            ch_data_beta = epochs_beta.copy().pick(ch).to_data_frame()

            for cond1, cond2 in comparisons:
                data1 = ch_data[ch_data['condition'] == cond1]
                data1 = data1.pivot(index='epoch', columns='time', values=ch).values
                data2 = ch_data[ch_data['condition'] == cond2]
                data2 = data2.pivot(index='epoch', columns='time', values=ch).values
                
                if data1.shape[0] < 2 or data2.shape[0] < 2:
                    continue

                t_stat, p_val = ttest_ind(data1, data2, axis=0, equal_var=False, nan_policy='omit')
                # _, p_val_corrected, _, _ = multipletests(p_val, method='fdr_bh')
                p_val_corrected = p_val # Use uncorrected p-values for now
                if (p_val_corrected < 0.05).any():
                    # print(f'Significant difference found for {ch} between {cond1} and {cond2} in subject {subj}, session {sess}')
                    stats_df = pd.DataFrame({
                        'subject': subj,
                        'session': sess,
                        'channel': ch,
                        'comparison': f'{cond1}_vs_{cond2}',
                        'max_tstat': [np.nanmax(t_stat)],
                        'min_tstat': [np.nanmin(t_stat)],
                        'min_pval': [np.nanmin(p_val_corrected)],
                        'significant_times': [ch_data['time'].unique()[np.where(p_val_corrected < 0.05)[0]].tolist()],
                        'significant_tidxs': [np.where(p_val_corrected < 0.05)[0].tolist()],
                        'all_tstats': [t_stat.tolist()],
                        'dimensions': [{'tstat': t_stat.shape, 'pval': p_val.shape, 'times': ch_data['time'].unique().shape}],
                    })
                    evoked_stats_list.append(stats_df)
                    plt.figure(figsize=(10, 5))
                    sns.lineplot(data=ch_data, x='time', y=ch, hue='condition', errorbar=('se',1))
                    plt.title(f'{subj} {sess} {ch} {cond1} vs {cond2}\nMin p={np.nanmin(p_val_corrected):.4f}')
                    plt.xlabel('Time (s)')
                    plt.ylabel('Normalized amplitude (z-score)')
                    plt.axvline(0, color='k', linestyle='--')
                    for t in ch_data['time'].unique()[np.where(p_val_corrected < 0.05)[0]]:
                        plt.axvline(t, color='r', alpha=0.3)
                    plt.legend(title='Condition')
                    plt.tight_layout()
                    plt.savefig(os.path.join(evoked_plotting_dir, f'{cond1}_vs_{cond2}_{ch}_evoked.png'))
                    plt.close()
                    
                data1_lowfreq = ch_data_lowfreq[ch_data_lowfreq['condition'] == cond1]
                data1_lowfreq = data1_lowfreq.pivot(index='epoch', columns='time', values=ch).values
                data2_lowfreq = ch_data_lowfreq[ch_data_lowfreq['condition'] == cond2]
                data2_lowfreq = data2_lowfreq.pivot(index='epoch', columns='time', values=ch).values

                t_stat_lowfreq, p_val_lowfreq = ttest_ind(data1_lowfreq, data2_lowfreq, axis=0, equal_var=False, nan_policy='omit')
                # Correct for multiple comparisons using Bonferroni
                # _, p_val_lowfreq_corrected, _, _ = multipletests(p_val_lowfreq, method='bonferroni')
                p_val_lowfreq_corrected = p_val_lowfreq # Use uncorrected p-values for now
                if (p_val_lowfreq_corrected < 0.05).any():
                    # print(f'Significant difference found for {ch} between {cond1} and {cond2} in subject {subj}, session {sess}')
                    stats_df = pd.DataFrame({
                        'subject': subj,
                        'session': sess,
                        'channel': ch,
                        'comparison': f'{cond1}_vs_{cond2}',
                        'max_tstat': [np.nanmax(t_stat_lowfreq)],
                        'min_tstat': [np.nanmin(t_stat_lowfreq)],
                        'min_pval': [np.nanmin(p_val_lowfreq_corrected)],
                        'significant_times': [ch_data_lowfreq['time'].unique()[np.where(p_val_lowfreq_corrected < 0.05)[0]].tolist()],
                        'significant_tidxs': [np.where(p_val_lowfreq_corrected < 0.05)[0].tolist()],
                        'all_tstats': [t_stat_lowfreq.tolist()],
                        'dimensions': [{'tstat': t_stat_lowfreq.shape, 'pval': p_val_lowfreq.shape, 'times': ch_data_lowfreq['time'].unique().shape}],
                    })
                    lowfreq_stats_list.append(stats_df)
                    plt.figure(figsize=(10, 5))
                    sns.lineplot(data=ch_data_lowfreq, x='time', y=ch, hue='condition', errorbar=('se',1))
                    plt.title(f'{subj} {sess} {ch} {cond1} vs {cond2}\nMin p={np.nanmin(p_val_lowfreq_corrected):.4f}')
                    plt.xlabel('Time (s)')
                    plt.ylabel('Normalized amplitude (z-score)')
                    plt.axvline(0, color='k', linestyle='--')
                    for t in ch_data_lowfreq['time'].unique()[np.where(p_val_lowfreq_corrected < 0.05)[0]]:
                        plt.axvline(t, color='r', alpha=0.3)
                    plt.legend(title='Condition')
                    plt.tight_layout()
                    plt.savefig(os.path.join(lowfreq_plotting_dir, f'{cond1}_vs_{cond2}_{ch}_lowfreq.png'))
                    plt.close()

                data1_beta = ch_data_beta[ch_data_beta['condition'] == cond1]
                data1_beta = data1_beta.pivot(index='epoch', columns='time', values=ch).values
                data2_beta = ch_data_beta[ch_data_beta['condition'] == cond2]
                data2_beta = data2_beta.pivot(index='epoch', columns='time', values=ch).values
                
                t_stat_beta, p_val_beta = ttest_ind(data1_beta, data2_beta, axis=0, equal_var=False, nan_policy='omit')
                # Correct for multiple comparisons using Bonferroni
                # _, p_val_beta_corrected, _, _ = multipletests(p_val_beta, method='bonferroni')
                p_val_beta_corrected = p_val_beta # Use uncorrected p-values for now
                if (p_val_beta_corrected < 0.05).any():
                    # print(f'Significant difference found for {ch} between {cond1} and {cond2} in subject {subj}, session {sess}')
                    stats_df = pd.DataFrame({
                        'subject': subj,
                        'session': sess,
                        'channel': ch,
                        'comparison': f'{cond1}_vs_{cond2}',
                        'max_tstat': [np.nanmax(t_stat_beta)],
                        'min_tstat': [np.nanmin(t_stat_beta)],
                        'min_pval': [np.nanmin(p_val_beta_corrected)],
                        'significant_times': [ch_data_beta['time'].unique()[np.where(p_val_beta_corrected < 0.05)[0]].tolist()],
                        'significant_tidxs': [np.where(p_val_beta_corrected < 0.05)[0].tolist()],
                        'all_tstats': [t_stat_beta.tolist()],
                        'dimensions': [{'tstat': t_stat_beta.shape, 'pval': p_val_beta.shape, 'times': ch_data_beta['time'].unique().shape}],
                    })
                    beta_stats_list.append(stats_df)
                    plt.figure(figsize=(10, 5))
                    sns.lineplot(data=ch_data_beta, x='time', y=ch, hue='condition', errorbar=('se',1))
                    plt.title(f'{subj} {sess} {ch} {cond1} vs {cond2}\nMin p={np.nanmin(p_val_beta_corrected):.4f}')
                    plt.xlabel('Time (s)')
                    plt.ylabel('Normalized amplitude (z-score)')
                    plt.axvline(0, color='k', linestyle='--')
                    for t in ch_data_beta['time'].unique()[np.where(p_val_beta_corrected < 0.05)[0]]:
                        plt.axvline(t, color='r', alpha=0.3)
                    plt.legend(title='Condition')
                    plt.tight_layout()
                    plt.savefig(os.path.join(beta_plotting_dir, f'{cond1}_vs_{cond2}_{ch}_beta.png'))
                    plt.close()

        evoked_stats_df = pd.concat(evoked_stats_list, ignore_index=True)
        evoked_stats_df.to_csv(os.path.join(sess_outdir, f'{subj}_{sess}_evoked_stats.csv'), index=False)
        
        lowfreq_stats_df = pd.concat(lowfreq_stats_list, ignore_index=True)
        lowfreq_stats_df.to_csv(os.path.join(sess_outdir, f'{subj}_{sess}_lowfreq_stats.csv'), index=False)
        
        beta_stats_df = pd.concat(beta_stats_list, ignore_index=True)
        beta_stats_df.to_csv(os.path.join(sess_outdir, f'{subj}_{sess}_beta_stats.csv'), index=False)
        
        
    # # Mark subject as complete
    # with open(os.path.join(subj_outdir, 'raw_extraction_complete.txt'), 'w') as f:
    #     f.write(f'Subject {subj} processing complete.\n')

#%%
# Load and combine all statistics
all_evoked_stats = []
all_lowfreq_stats = []
all_beta_stats = []
for subj in subjects:
    
    subj_outdir = os.path.join(subject_specific_outdir, subj)
    if not os.path.exists(subj_outdir):
        continue
    
    sessions = [x for x in os.listdir(subj_outdir) if 'day' in x]
    for sess in sessions:
        sess_outdir = os.path.join(subj_outdir, sess)
        if not os.path.exists(sess_outdir):
            continue
        
        evoked_stats_outname = os.path.join(sess_outdir, f'{subj}_{sess}_evoked_stats.csv')
        lowfreq_stats_outname = os.path.join(sess_outdir, f'{subj}_{sess}_lowfreq_stats.csv')
        beta_stats_outname = os.path.join(sess_outdir, f'{subj}_{sess}_beta_stats.csv')
        
        if os.path.exists(evoked_stats_outname):
            evoked_stats_df = pd.read_csv(evoked_stats_outname)
            all_evoked_stats.append(evoked_stats_df)
        
        if os.path.exists(lowfreq_stats_outname):
            lowfreq_stats_df = pd.read_csv(lowfreq_stats_outname)
            all_lowfreq_stats.append(lowfreq_stats_df)
        
        if os.path.exists(beta_stats_outname):
            beta_stats_df = pd.read_csv(beta_stats_outname)
            all_beta_stats.append(beta_stats_df)
all_evoked_stats_df = pd.concat(all_evoked_stats, ignore_index=True)
all_lowfreq_stats_df = pd.concat(all_lowfreq_stats, ignore_index=True)
all_beta_stats_df = pd.concat(all_beta_stats, ignore_index=True)

#%% Filter results using user-defined criteria

results_timeperiod = [-0.2, 0.2]
num_contiguous_timepoints = 10
all_evoked_stats_df_filtered = all_evoked_stats_df[all_evoked_stats_df['significant_times'].apply(lambda x: any([t >= results_timeperiod[0] and t <= results_timeperiod[1] for t in eval(x)]))].copy()
# Replace significant times with only those within the results_timeperiod
all_evoked_stats_df_filtered['significant_times'] = all_evoked_stats_df_filtered['significant_times'].apply(lambda x: [t for t in eval(x) if t >= results_timeperiod[0] and t <= results_timeperiod[1]])
# Select only rows where there are at least the specificed number of contiguous significant timepoints
all_evoked_stats_df_filtered['num_contiguous_tidxs'] = all_evoked_stats_df_filtered['significant_tidxs'].apply(lambda x: count_contiguous(eval(x)))
all_evoked_stats_df_filtered = all_evoked_stats_df_filtered[all_evoked_stats_df_filtered['num_contiguous_tidxs'] >= num_contiguous_timepoints]

all_lowfreq_stats_df_filtered = all_lowfreq_stats_df[all_lowfreq_stats_df['significant_times'].apply(lambda x: any([t >= results_timeperiod[0] and t <= results_timeperiod[1] for t in eval(x)]))].copy()
# Replace significant times with only those within the results_timeperiod
all_lowfreq_stats_df_filtered['significant_times'] = all_lowfreq_stats_df_filtered['significant_times'].apply(lambda x: [t for t in eval(x) if t >= results_timeperiod[0] and t <= results_timeperiod[1]])
# Select only rows where there are at least the specificed number of contiguous significant timepoints
all_lowfreq_stats_df_filtered['num_contiguous_tidxs'] = all_lowfreq_stats_df_filtered['significant_tidxs'].apply(lambda x: count_contiguous(eval(x)))
all_lowfreq_stats_df_filtered = all_lowfreq_stats_df_filtered[all_lowfreq_stats_df_filtered['num_contiguous_tidxs'] >= num_contiguous_timepoints]

all_beta_stats_df_filtered = all_beta_stats_df[all_beta_stats_df['significant_times'].apply(lambda x: any([t >= results_timeperiod[0] and t <= results_timeperiod[1] for t in eval(x)]))].copy()
# Replace significant times with only those within the results_timeperiod
all_beta_stats_df_filtered['significant_times'] = all_beta_stats_df_filtered['significant_times'].apply(lambda x: [t for t in eval(x) if t >= results_timeperiod[0] and t <= results_timeperiod[1]])
# Select only rows where there are at least the specificed number of contiguous significant timepoints
all_beta_stats_df_filtered['num_contiguous_tidxs'] = all_beta_stats_df_filtered['significant_tidxs'].apply(lambda x: count_contiguous(eval(x)))
all_beta_stats_df_filtered = all_beta_stats_df_filtered[all_beta_stats_df_filtered['num_contiguous_tidxs'] >= num_contiguous_timepoints]

#%% Plot regions where we see significant differences

# First let's aggregate subject labels
all_labels = []
for subj in subjects:
    subj_labels_fname = os.path.join(labels_dir, f'{subj}.labels.csv')
    subj_labels = pd.read_csv(subj_labels_fname)
    subj_labels = subj_labels[subj_labels['Type'] == 'SEEG']
    subj_labels['subject'] = subj
    all_labels.append(subj_labels)
all_labels = pd.concat(all_labels, ignore_index=True)

if not os.path.exists(os.path.join(outdir, 'all_contacts_all_labels.nii.gz')):
    # Plot all_labels as an image for controlling purposes
    all_labels_complete = all_labels.dropna(subset=['mni_x', 'mni_y', 'mni_z'])
    # Project to left side
    all_labels_complete['mni_x'] = all_labels_complete['mni_x'].apply(lambda x: x*-1 if x > 0 else x)
    all_labels_complete['weight'] = 1
    all_labels_img = generate_volumetric(all_labels_complete, smoothing_kernel=2, sphere_radius=10, return_img=False, aggregate_mode='sum')
    # Retain only values > 0.5 but don't binarize
    all_labels_img = np.where(all_labels_img > 0.5, all_labels_img, 0)
    all_labels_img = nib.Nifti1Image(all_labels_img, nib.load(mni_path).affine)
    nib.save(all_labels_img, os.path.join(outdir, 'all_contacts_all_labels.nii.gz'))
else:
    all_labels_img = nib.load(os.path.join(outdir, 'all_contacts_all_labels.nii.gz'))

# Start with low frequency activity
significant_lowfreq = all_lowfreq_stats_df_filtered.copy()
significant_lowfreq['channel_monopolar'] = significant_lowfreq['channel'].apply(lambda x: x.split('-')[0])
significant_lowfreq = pd.merge(significant_lowfreq, all_labels, left_on=['subject', 'channel_monopolar'], right_on=['subject', 'Label'], how='left')
significant_lowfreq = significant_lowfreq.dropna(subset=['mni_x', 'mni_y', 'mni_z'])
significant_lowfreq['weight'] = np.where(np.abs(significant_lowfreq['min_tstat']) > np.abs(significant_lowfreq['max_tstat']),-1,1)
# Project to left side
significant_lowfreq['mni_x'] = significant_lowfreq['mni_x'].apply(lambda x: x*-1 if x > 0 else x)

for comparison in significant_lowfreq['comparison'].unique():
    significant_lowfreq_comp = significant_lowfreq[significant_lowfreq['comparison'] == comparison]
    significant_lowfreq_img_data = generate_volumetric(significant_lowfreq_comp, weight_colname='weight', smoothing_kernel=2, sphere_radius=10, return_img=False, aggregate_mode='sum')
    significant_lowfreq_img = nib.Nifti1Image(significant_lowfreq_img_data, nib.load(mni_path).affine)
    nib.save(significant_lowfreq_img, os.path.join(outdir, f'all_contacts_significant_lowfreq_{comparison}.nii.gz'))
    # And also plot the proportion
    significant_lowfreq_img_proportion = significant_lowfreq_img_data / all_labels_img.get_fdata()
    significant_lowfreq_img_proportion = nib.Nifti1Image(significant_lowfreq_img_proportion, nib.load(mni_path).affine)
    nib.save(significant_lowfreq_img_proportion, os.path.join(outdir, f'all_contacts_significant_lowfreq_{comparison}_proportion.nii.gz'))

# Next let' s do beta activity
significant_beta = all_beta_stats_df_filtered.copy()
significant_beta['channel_monopolar'] = significant_beta['channel'].apply(lambda x: x.split('-')[0])
significant_beta = pd.merge(significant_beta, all_labels, left_on=['subject', 'channel_monopolar'], right_on=['subject', 'Label'], how='left')
significant_beta = significant_beta.dropna(subset=['mni_x', 'mni_y', 'mni_z'])
significant_beta['weight'] = np.where(np.abs(significant_beta['min_tstat']) > np.abs(significant_beta['max_tstat']),-1,1)
# Project to left side
significant_beta['mni_x'] = significant_beta['mni_x'].apply(lambda x: x*-1 if x > 0 else x)

for comparison in significant_beta['comparison'].unique():
    significant_beta_comp = significant_beta[significant_beta['comparison'] == comparison]
    significant_beta_img = generate_volumetric(significant_beta_comp, weight_colname='weight', smoothing_kernel=2, sphere_radius=10, return_img=True, aggregate_mode='sum')
    nib.save(significant_beta_img, os.path.join(outdir, f'all_contacts_significant_beta_{comparison}.nii.gz'))
    
#%% Plot a specific subject/channel combination
subj = EXAMPLE_SUBJECT
channel = 'CMN1-CMN2'
events_to_plot = ['low_win', 'low_lose']
sess = [x for x in os.listdir(os.path.join(processed_path, subj)) if 'day' in x][0] # All subjects only have one session

sess_outdir = os.path.join(subject_specific_outdir, subj, sess)
epochs = mne.read_epochs(os.path.join(sess_outdir, f'{subj}_{sess}-epo.fif'))
ch_data = epochs.copy().pick(channel).to_data_frame()
ch_data = ch_data[ch_data['condition'].isin(events_to_plot)]
ch_data = ch_data[(ch_data['time'] >= interested_timeperiod[0]) & (ch_data['time'] <= interested_timeperiod[1])]

ch_data_lowfreq = epochs.copy().pick(channel).filter(1, 8, verbose=False)
ch_data_lowfreq = ch_data_lowfreq.apply_hilbert(envelope=True).to_data_frame()
ch_data_lowfreq = ch_data_lowfreq[ch_data_lowfreq['condition'].isin(events_to_plot)]
ch_data_lowfreq = ch_data_lowfreq[(ch_data_lowfreq['time'] >= interested_timeperiod[0]) & (ch_data_lowfreq['time'] <= interested_timeperiod[1])]


sns.lineplot(data=ch_data_lowfreq, x='time', y=channel, hue='condition', errorbar=('se',1))
