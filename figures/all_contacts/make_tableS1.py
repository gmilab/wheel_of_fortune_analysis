import os, re, ast
import pandas as pd

B = '${WOF_WORK}/wof_revision/derivatives'
S = os.path.join(B, 'nmf_summary')
HERE = os.path.dirname(os.path.abspath(__file__))

src = open(os.path.join(HERE, 'fig_row_v2.py')).read()
m = re.search(r'^NAMES = \{.*?^\}', src, re.S | re.M)
_txt = m.group(0).split('=', 1)[1].strip()
_txt = _txt.replace('VSL:', "'VS (manual)':")
NAMES = ast.literal_eval(_txt)
NAMES.setdefault('VS (manual)', 'Ventral striatum (manual)')
NAMES.update({
 'ACC_sub_L': 'Subgenual anterior cingulate cortex',
 'ACC_sup_L': 'Supracallosal anterior cingulate cortex',
 'Frontal_Inf_Orb_2_L': 'Inferior frontal gyrus, orbital part',
 'Frontal_Med_Orb_L': 'Superior frontal gyrus, medial orbital part',
 'OFCant_L': 'Anterior orbital gyrus',
 'OFCmed_L': 'Medial orbital gyrus',
 'OFCpost_L': 'Posterior orbital gyrus',
 'Occipital_Inf_L': 'Inferior occipital gyrus',
 'Occipital_Mid_L': 'Middle occipital gyrus',
 'Occipital_Sup_L': 'Superior occipital gyrus',
 'Olfactory_L': 'Olfactory cortex',
 'Rectus_L': 'Gyrus rectus',
 'Temporal_Pole_Sup_L': 'Superior temporal pole',
 'Thal_PuL_L': 'Thalamus, lateral pulvinar',
 'Thal_VL_L': 'Thalamus, ventral lateral nucleus',
 'Calcarine_L': 'Calcarine fissure and surrounding cortex',
 'Cuneus_L': 'Cuneus',
 'Precuneus_L': 'Precuneus',
 'Fusiform_L': 'Fusiform gyrus',
})


def pretty(k):
    if k in NAMES:
        return NAMES[k]
    s = k[:-2] if k.endswith('_L') or k.endswith('_R') else k
    return s.replace('_', ' ')


def members(comp):
    f = os.path.join(B, 'nmf_rerun_Oct2026', comp, 'region_motif_weights.csv')
    ix = pd.read_csv(f, index_col=0).index
    s = {str(i).replace('tfr_lmer_', '').replace('.csv', '') for i in ix}
    if 'VS' in s:
        s.add('VS (manual)')
    return s


out = members('low_win_lose')
cho = members('high_spinner_low_spinner')

t = pd.read_csv(os.path.join(S, 'TableS1_region_counts.csv'))
t['Region'] = t.region.map(pretty)
t['Atlas label'] = t.region
t['Participants'] = t.n_subjects.astype(int)
t['Bipolar channels'] = t.n_contacts.astype(int)
t['Outcome contrast'] = t.region.map(lambda r: 'Yes' if r in out else 'No')
t['Risk selection contrast'] = t.region.map(
    lambda r: 'Yes' if r in cho else 'No')

cols = ['Region', 'Atlas label', 'Participants', 'Bipolar channels',
        'Outcome contrast', 'Risk selection contrast']
t = t[cols].sort_values('Region').reset_index(drop=True)
p = os.path.join(S, 'TableS1_formatted.csv')
t.to_csv(p, index=False)

print(t.to_string(index=False))
print('\nrows: %d' % len(t))
print('participants 1 to %d, channels %d to %d'
      % (t.Participants.max(), t['Bipolar channels'].min(),
         t['Bipolar channels'].max()))
print('entered outcome contrast: %d, risk selection: %d'
      % ((t['Outcome contrast'] == 'Yes').sum(),
         (t['Risk selection contrast'] == 'Yes').sum()))
print('\nwrote', p)
