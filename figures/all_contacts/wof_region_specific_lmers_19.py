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
from pymer4.models import Lmer

import scipy.ndimage
from seegloc.fuzzyquery_aal import lookup_aal_region

import mne

import nibabel as nib

from tqdm import tqdm
import re
import io
import contextlib
from joblib import Parallel, delayed

# User-defined variables
tfr_dir = ('${WOF_WORK}/wof_revision/derivatives/region_specific_tfrs')
outdir = ('${WOF_WORK}/wof_revision/derivatives/region_specific_tfr_lmers') # Where region-specific TFRs will be stored
labels_dir = '${WOF_SOURCE}/seeg/labels'
target_sfreq = 256
interested_timeperiod = [-1, 1.0]
overwrite = False # If True, will overwrite existing files

mni_path = '/usr/local/fsl/data/standard/MNI152_T1_1mm_brain.nii.gz'
sphere_radius = 10

comparisons = {
    'low_win_lose': ('low_win', 'low_lose'),
    'high_win_lose': ('high_win', 'high_lose'),
    'high_spinner_low_spinner': ('high_spinner', 'low_spinner'),
    'high_win_low_win': ('high_win', 'low_win'),
    'high_lose_low_lose': ('high_lose', 'low_lose'),
}

if not os.path.exists(outdir):
    os.makedirs(outdir)

##########################################################################################################################################################
# Functions
##########################################################################################################################################################

def fit_model(freq, time, tmp, lmer_condition_var):
    # print(f'Fitting model for freq: {freq}, time: {time}')
    if len(tmp) < 10:
        return None
    model = Lmer('value ~ condition + (1|channel) + (1|subject)', data=tmp)
    f = io.StringIO()
    with contextlib.redirect_stdout(f):
        model.fit()
    # model.fit()
    result = model.summary().to_dict()
    return {
        'freq': freq,
        'time': time,
        'tstat': result['T-stat'][f'condition{lmer_condition_var}'],
        'pval': result['P-val'][f'condition{lmer_condition_var}'],
        'estimate': result['Estimate'][f'condition{lmer_condition_var}'],
        'residuals': np.abs(model.residuals).mean()
    }


#%%
##########################################################################################################################################################
# Main
##########################################################################################################################################################

all_rois = os.listdir(tfr_dir)

for roi in all_rois:
    
    print()
    print('='*50)
    print(f'Processing ROI: {roi}')
    print('='*50)
    
    roi_tfr_dir = os.path.join(tfr_dir, roi)
    files_list = os.listdir(roi_tfr_dir) # One file per subject
    if len(files_list) < 3:
        print(f"Not enough files found for ROI {roi}, skipping...")
        continue
    
    # roi_outdir = os.path.join(outdir, roi)
    # if not os.path.exists(roi_outdir):
    #     os.makedirs(roi_outdir)
    
    roi_tfrs_concatenated = []
    print(f'Loading and concatenating TFRs for ROI...')
    for f in tqdm(files_list):
        subj = f.split('_')[0]
        f_tfr = mne.time_frequency.read_tfrs(os.path.join(roi_tfr_dir, f), verbose=False)
        # # Uncomment here to normalize data (not routinely done, because we are going to use nested mixed-effects models for analysis)
        # f_tfr[0]._data = zscore(f_tfr[0]._data, axis=3)
        f_df = f_tfr[0].to_data_frame(long_format=True, verbose=False)
        # Strip '-' from channel names
        f_df['channel'] = f_df['channel'].str.replace('-', '')
        f_df['subject'] = subj
        roi_tfrs_concatenated.append(f_df)
    roi_tfrs_concatenated = pd.concat(roi_tfrs_concatenated, ignore_index=True)
    
    # tmp = roi_tfrs_concatenated.groupby(['subject', 'freq', 'time'])['value'].mean()
    
    # Generate LMER results
    for comparison_name, interested_events in comparisons.items():
        print(f'Processing comparison: {comparison_name}')
        comparison_outdir = os.path.join(outdir, comparison_name)
        if not os.path.exists(comparison_outdir):
            os.makedirs(comparison_outdir)
        # if comparison_name == 'high_spinner_low_spinner': break # For debugging
        lmer_condition_var = max(interested_events)
        # Filter dataframe for the two conditions of interest
        modelling_df = roi_tfrs_concatenated[roi_tfrs_concatenated['condition'].isin(interested_events)].copy()
        # Filter for time period of interest
        modelling_df = modelling_df[(modelling_df['time'] >= interested_timeperiod[0]) & (modelling_df['time'] <= interested_timeperiod[1])]
        lmer_results_outname = os.path.join(comparison_outdir, f'tfr_lmer_{roi}.csv')
        if not os.path.exists(lmer_results_outname):
            grouped = modelling_df.groupby(['freq', 'time'])
            results = Parallel(n_jobs=16)(
                delayed(fit_model)(freq, time, group, lmer_condition_var=lmer_condition_var)
                for (freq, time), group in grouped
            )
            lmer_results_df = pd.DataFrame(results)
            lmer_results_df.to_csv(lmer_results_outname, index=False)
    
# %%
