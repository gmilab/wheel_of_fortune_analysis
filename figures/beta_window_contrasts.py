# Window-mean pre-choice beta compared between the three choice conditions,
# one lme4 model per contrast with a participant random intercept, so these
# match the windowed estimates in Figure 2. Run with the shared lab environment.
import ast, glob, os
import numpy as np, pandas as pd
from pymer4.models import Lmer

ROOT = '${WOF_WORK}'
B = os.path.join(ROOT, 'wof_revision', 'derivatives')
PBC = os.path.join(ROOT, 'wof_revision', 'scripts', 'plot_beta_choice.py')
OUT = os.path.join(B, 'beta_window_contrasts')
WIN = (-0.12, 0.0)
COND = ['low_spinner', 'neutral_spinner', 'high_spinner']
NICE = {'low_spinner': 'chose safe', 'neutral_spinner': 'balanced wheel',
        'high_spinner': 'chose risky'}

assert OUT.startswith('${WOF_WORK}/'), 'refusing to write outside own tree'
os.makedirs(OUT, exist_ok=True)


def _consts(path):
    out = {}
    for node in ast.parse(open(path).read()).body:
        if (isinstance(node, ast.Assign) and len(node.targets) == 1
                and isinstance(node.targets[0], ast.Name)):
            try:
                out[node.targets[0].id] = ast.literal_eval(node.value)
            except Exception:
                pass
    return out


def _col(df, cands):
    for c in cands:
        for col in df.columns:
            if col.lower() == c:
                return col
    raise RuntimeError('missing column, have %s' % list(df.columns))


def _pick(cols, *needles):
    for n in needles:
        for c in cols:
            if n in str(c).lower():
                return c
    raise RuntimeError('no column matching %s in %s' % (needles, list(cols)))


beta_dir = _consts(PBC)['BETA_DIR']
files = sorted(glob.glob(os.path.join(beta_dir,
                                      '*_striatum_betaband_epochs.csv')))
print('%d epoch files under %s' % (len(files), beta_dir))

frames = []
for f in files:
    d = pd.read_csv(f)
    if 'session' in d.columns:
        d = d[d.session == d.session.min()]
    ct = _col(d, ['time'])
    cc = _col(d, ['condition'])
    cv = _col(d, ['amplitude_envelope_normalized', 'envelope', 'amplitude'])
    ce = _col(d, ['epoch', 'trial', 'epoch_uid'])
    cs = _col(d, ['subject', 'participant'])
    d = d[d[cc].isin(COND) & d[ct].between(*WIN)]
    if d.empty:
        continue
    frames.append(d.groupby([cs, cc, ce])[cv].mean().rename('v')
                   .reset_index()
                   .rename(columns={cs: 'subject', cc: 'condition',
                                    ce: 'epoch'}))

T = pd.concat(frames, ignore_index=True)
T.to_csv(os.path.join(OUT, 'trial_window_means.csv'), index=False)
print('%d trials, %d participants' % (len(T), T.subject.nunique()))
print(T.groupby('condition')['v'].agg(['count', 'mean']).to_string())
print('')

PAIRS = [('low_spinner', 'high_spinner'),
         ('low_spinner', 'neutral_spinner'),
         ('high_spinner', 'neutral_spinner')]
rows = []
for a, b in PAIRS:
    s = T[T.condition.isin([a, b])].copy()
    s['cond'] = (s.condition == a).astype(float)
    m = Lmer('v ~ cond + (1|subject)', data=s)
    m.fit(summarize=False)
    co = m.coefs
    lo_c = _pick(co.columns, '2.5')
    hi_c = _pick(co.columns, '97.5')
    p_c = _pick(co.columns, 'p-val', 'pval', 'p_val')
    r = co.loc['cond']
    rows.append(dict(contrast='%s_vs_%s' % (a, b),
                     label='%s minus %s' % (NICE[a], NICE[b]),
                     estimate=float(r['Estimate']),
                     ci_lo=float(r[lo_c]), ci_hi=float(r[hi_c]),
                     p=float(r[p_c]),
                     n_trials=int(len(s)),
                     n_subjects=int(s.subject.nunique())))
    print('  %-34s %+.4f [%+.4f, %+.4f]  p = %.6f  (%d trials, %d participants)'
          % (rows[-1]['label'], rows[-1]['estimate'], rows[-1]['ci_lo'],
             rows[-1]['ci_hi'], rows[-1]['p'], rows[-1]['n_trials'],
             rows[-1]['n_subjects']))

pd.DataFrame(rows).to_csv(os.path.join(OUT, 'window_contrasts.csv'),
                          index=False)
print('\nwrote window_contrasts.csv and trial_window_means.csv in %s' % OUT)
