# Outcome-locked beta envelope, window means per trial, compared between
# outcomes and between risk levels. Same measure and model family as the
# 1-4 Hz windowed analyses. Run with the shared lab environment (pymer4 needs rpy2).
import ast, glob, os
import numpy as np, pandas as pd
from pymer4.models import Lmer

ROOT = '${WOF_WORK}'
B = os.path.join(ROOT, 'wof_revision', 'derivatives')
PBC = os.path.join(ROOT, 'wof_revision', 'scripts', 'plot_beta_choice.py')
OUT = os.path.join(B, 'beta_outcome_envelope')
CELLS = ['low_lose', 'low_win', 'neutral_lose', 'neutral_win',
         'high_lose', 'high_win']
WINDOWS = {'0.2 to 0.6': (0.2, 0.6), '-0.2 to 0.2': (-0.2, 0.2),
           '0.0 to 0.5': (0.0, 0.5)}
PAIRS = [('low_lose', 'low_win'), ('low_lose', 'high_lose'),
         ('low_lose', 'neutral_lose'), ('low_lose', 'high_win')]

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


def pick(cols, *cands):
    for cand in cands:
        for c in cols:
            if str(c).lower().replace(' ', '') == cand:
                return c
    raise RuntimeError('no column among %s in %s' % (cands, list(cols)))


beta_dir = _consts(PBC)['BETA_DIR']
files = sorted(glob.glob(os.path.join(beta_dir, '*_striatum_betaband_epochs.csv')))
print('%d epoch files under %s' % (len(files), beta_dir))

frames = []
for f in files:
    d = pd.read_csv(f)
    d = d[(d.session == d.session.min()) & (d.condition.isin(CELLS))]
    if not len(d):
        print('  %s: no outcome epochs' % os.path.basename(f))
        continue
    for wname, (a, b) in WINDOWS.items():
        w = d[(d.time >= a) & (d.time <= b)]
        g = (w.groupby(['subject', 'condition', 'epoch'])
             ['amplitude_envelope_normalized'].mean().reset_index())
        g['window'] = wname
        frames.append(g)
    print('  %s: %d epochs' % (os.path.basename(f), d.epoch.nunique()))

T = pd.concat(frames, ignore_index=True).rename(
    columns={'amplitude_envelope_normalized': 'v'})
T['risk'] = T.condition.str.split('_').str[0]
T['win_lose'] = T.condition.str.split('_').str[1]
T.to_csv(os.path.join(OUT, 'trial_window_means.csv'), index=False)

lines = []
def say(s):
    print(s)
    lines.append(str(s))

say('participants: %d | trials per window: %d'
    % (T.subject.nunique(), int(len(T) / len(WINDOWS))))

rows = []
for wname in WINDOWS:
    W = T[T.window == wname].copy()
    say('')
    say('=== window %s s ===' % wname)
    pm = W.groupby(['subject', 'risk', 'win_lose'])['v'].mean().reset_index()
    say('participant means by cell')
    say(pm.pivot_table(index='risk', columns='win_lose', values='v',
                       aggfunc='mean').round(4).to_string())
    say('participants per cell')
    say(pm.pivot_table(index='risk', columns='win_lose', values='v',
                       aggfunc='count').to_string())

    for formula, title in (
            ('v ~ win_lose + (1|subject)', 'VALENCE ALONE'),
            ('v ~ win_lose + risk + (1|subject)', 'VALENCE PLUS RISK'),
            ('v ~ win_lose * risk + (1|subject)', 'VALENCE BY RISK')):
        say('')
        say('%s   %s' % (title, formula))
        m = Lmer(formula, data=W)
        m.fit(summarize=False)
        co = m.coefs
        E, L, H, P = (pick(co.columns, 'estimate'),
                      pick(co.columns, '2.5_ci', '2.5ci'),
                      pick(co.columns, '97.5_ci', '97.5ci'),
                      pick(co.columns, 'p-val', 'pval', 'p_val'))
        for name in co.index:
            if str(name) == '(Intercept)':
                continue
            say('  %-32s b = %+.4f  95%% CI %+.4f to %+.4f  p = %.6f'
                % (name, co.loc[name, E], co.loc[name, L], co.loc[name, H],
                   co.loc[name, P]))
            rows.append(dict(window=wname, model=title, term=str(name),
                             estimate=co.loc[name, E], ci_lo=co.loc[name, L],
                             ci_hi=co.loc[name, H], p=co.loc[name, P]))

    say('')
    say('PAIRWISE CELL CONTRASTS (one model each)')
    for a, b in PAIRS:
        S = W[W.condition.isin([a, b])].copy()
        S['cond'] = np.where(S.condition == a, 'A_' + a, 'B_' + b)
        m = Lmer('v ~ cond + (1|subject)', data=S)
        m.fit(summarize=False)
        co = m.coefs
        E, L, H, P = (pick(co.columns, 'estimate'),
                      pick(co.columns, '2.5_ci', '2.5ci'),
                      pick(co.columns, '97.5_ci', '97.5ci'),
                      pick(co.columns, 'p-val', 'pval', 'p_val'))
        term = [i for i in co.index if str(i) != '(Intercept)'][0]
        est, lo, hi = (-co.loc[term, E], -co.loc[term, H], -co.loc[term, L])
        say('  %-30s %+.4f  95%% CI %+.4f to %+.4f  p = %.6f  n = %d'
            % ('%s minus %s' % (a, b), est, lo, hi, co.loc[term, P],
               S.subject.nunique()))
        rows.append(dict(window=wname, model='pairwise',
                         term='%s minus %s' % (a, b), estimate=est,
                         ci_lo=lo, ci_hi=hi, p=co.loc[term, P]))

pd.DataFrame(rows).to_csv(os.path.join(OUT, 'beta_outcome_envelope.csv'),
                          index=False)
with open(os.path.join(OUT, 'summary.txt'), 'w') as fh:
    fh.write('\n'.join(lines) + '\n')
print('\nwrote trial_window_means.csv, beta_outcome_envelope.csv and'
      ' summary.txt in %s' % OUT)
