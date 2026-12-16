#%%
##########################################################################################################################################################
# Calculate TFRs for each intracranial contact from each subject and parse them by their AAL region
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
from seegloc.fuzzyquery_aal import lookup_aal_region

import mne

import nibabel as nib

from tqdm import tqdm
import re

# User-defined variables
processed_dir = ('${WOF_WORK}/wof_revision/derivatives/all_contacts')
outdir = ('${WOF_WORK}/wof_revision/derivatives/region_specific_tfrs') # Where region-specific TFRs will be stored
labels_dir = '${WOF_SOURCE}/seeg/labels'
target_sfreq = 256
interested_timeperiod = [-1, 1.0]
overwrite = False # If True, will overwrite existing files
N_JOBS = 16 # cap so we do not take every core on a shared node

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

subject_specific_outdir = os.path.join(processed_dir, 'subject_specific')
if not os.path.exists(subject_specific_outdir):
    raise ValueError(f'Please create the directory {subject_specific_outdir} first by running wof_all_contacts.py')
    
subjects = sorted(x for x in os.listdir(subject_specific_outdir)
                  if 'SEEG' in x)
import sys as _sys
if len(_sys.argv) > 1:
    subjects = [x for x in subjects
                if any(a in x for a in _sys.argv[1:])]
    print('[filter] %s' % subjects)
print('[subjects] %d to process' % len(subjects))

for subj in subjects:
    subj_outdir = os.path.join(subject_specific_outdir, subj)
    
    print()
    print('='*50)
    print(f'Processing subject {subj}')
    print('='*50)
    
    # Load the subject's labels
    subj_labels_fname = os.path.join(labels_dir, f'{subj}.labels.csv')
    if not os.path.exists(subj_labels_fname):
        print(f'Labels for {subj} not found, skipping...')
        continue
    subj_labels = pd.read_csv(subj_labels_fname)
    subj_labels = subj_labels[subj_labels['Type'] == 'SEEG']
    subj_labels = subj_labels.dropna(subset=['mni_x', 'mni_y', 'mni_z'])
    # If dataframe is blank after dropping NaNs, skip
    if subj_labels.shape[0] < 2:
        print(f'No valid labels found for subject {subj}, skipping...')
        continue
    # Convert labels to bipolar
    subj_labels_bipolar = convert_labels_to_bipolar(subj_labels['Label'].tolist(), return_as_df=True)
    subj_labels_bipolar['label_bipolar'] = subj_labels_bipolar['ch1'] + '-' + subj_labels_bipolar['ch2']
    subj_labels = pd.merge(subj_labels, subj_labels_bipolar[['ch1', 'label_bipolar']], left_on='Label', right_on='ch1', how='inner')
    # Identify AAL region corresponding to each contact
    subj_labels['coords_tuple'] = list(zip(subj_labels['mni_x'], subj_labels['mni_y'], subj_labels['mni_z']))
    subj_labels['aal_region'] = subj_labels['coords_tuple'].apply(lambda x: lookup_aal_region(x, fuzzy_dist=5)[1])
    # Conver all to left
    subj_labels['aal_region'] = subj_labels['aal_region'].apply(lambda x: x.replace('_R', '_L') if isinstance(x, str) else x)
    
    # Load the processed data for this subject
    sessions = [x for x in os.listdir(subj_outdir) if 'day' in x]
    for sess in sessions:
        sess_path = os.path.join(subj_outdir, sess)
        sess_outdir = os.path.join(subj_outdir, sess)
        if not os.path.exists(sess_outdir):
            raise ValueError(f'Session output directory {sess_outdir} does not exist')
        
        epochs_fname = os.path.join(sess_path, f'{subj}_{sess}-epo.fif')
        if not os.path.exists(epochs_fname):
            print(f'Epochs file {epochs_fname} not found, skipping...')
            continue
        print(f'Loading epochs...')
        epochs = mne.read_epochs(epochs_fname, preload=True, verbose=False)
        
        # Generate TFRs
        print(f'Generating TFRs...')
        freqs = np.arange(1, 41, 1)
        tfr = mne.time_frequency.tfr_multitaper(epochs, freqs=freqs, n_cycles=freqs/2, return_itc=False, average=False, verbose=False, n_jobs=N_JOBS)
        for roi in tqdm(subj_labels['aal_region'].unique()):
            if roi == 'Unknown' or roi == '':
                continue
            roi_outdir = os.path.join(outdir, roi)
            if not os.path.exists(roi_outdir):
                os.makedirs(roi_outdir)
            roi_tfr_fname = os.path.join(roi_outdir, f'{subj}_{sess}_{roi}_tfr.h5')
            if os.path.exists(roi_tfr_fname) and not overwrite:
                print(f'File {roi_tfr_fname} already exists, skipping...')
                continue
            roi_contacts = subj_labels[subj_labels['aal_region'] == roi]['label_bipolar'].tolist()
            # Keep only contacts that are in the epochs
            roi_contacts = [x for x in roi_contacts if x in epochs.ch_names]
            # if len(roi_contacts) == 0:
            #     print(f'No contacts found for region {roi} in subject {subj}, skipping...')
            #     continue
            roi_tfr = tfr.copy().pick_channels(roi_contacts)
            mne.time_frequency.write_tfrs(roi_tfr_fname, roi_tfr, overwrite=overwrite)
            # print(f'Saved TFR for region {roi} in subject {subj} to {roi_tfr_fname}')