"""Do risk preference rise and response time fall across the session?
Answers a comment on the Results sentence about progressively greater
risk-taking. Finds the trial table itself, fits two models, prints and stops.
"""
import glob, os, sys
import numpy as np, pandas as pd
import statsmodels.formula.api as smf
import statsmodels.api as sm

ROOT = '${WOF_WORK}/'
NEED_ANY = {'pid', 'participant_id', 'subject'}
OUT = ROOT + 'wof_revision/derivatives/session_trends_test'

cands = []
for p in glob.glob(ROOT + 'wof_revision/**/*.csv', recursive=True):
    try:
        h = pd.read_csv(p, nrows=3)
    except Exception:
        continue
    c = set(h.columns)
    has_pid   = bool(c & NEED_ANY)
    has_trial = bool(c & {'trial_index', 'trial', 'trial_number'})
    has_rt    = 'rt' in c
    has_risky = bool(c & {'risky', 'chose_high_risk', 'high_risk'})
    if has_pid and has_trial and (has_rt or has_risky):
        cands.append((p, len(c), has_rt, has_risky))
if not cands:
    sys.exit('no trial-level csv found with participant, trial and rt/risky columns')

cands.sort(key=lambda t: (-(t[2] and t[3]), -t[1]))
PATH = cands[0][0]
print('using %s' % PATH)
if len(cands) > 1:
    print('other candidates:')
    for p, n, a, b in cands[1:6]:
        print('   %s  (rt=%s risky=%s)' % (p, a, b))
print()

d = pd.read_csv(PATH)
pick = lambda opts: next((o for o in opts if o in d.columns), None)
PID = pick(['pid', 'participant_id', 'subject'])
TR  = pick(['trial_index', 'trial', 'trial_number'])
RISK = pick(['risky', 'chose_high_risk', 'high_risk'])
WHEEL = pick(['highly_imbalanced', 'wheel', 'wheel_type', 'steep'])

d['pid_'] = d[PID].astype(str)
d['trial_z'] = (d[TR] - d[TR].mean()) / d[TR].std()
print('%d rows, %d participants, trial range %s to %s'
      % (len(d), d.pid_.nunique(), d[TR].min(), d[TR].max()))
print('columns used: participant=%s trial=%s risky=%s wheel=%s\n'
      % (PID, TR, RISK, WHEEL))

lines = []

if RISK:
    s = d.dropna(subset=[RISK, 'trial_z']).copy()
    f = 'Q("%s") ~ trial_z' % RISK
    m = smf.gee(f, groups='pid_', data=s,
                family=sm.families.Binomial(),
                cov_struct=sm.cov_struct.Exchangeable()).fit()
    b = m.params['trial_z']; p = m.pvalues['trial_z']
    lo, hi = m.conf_int().loc['trial_z']
    print('=== 1  high-risk choice across the session  (n=%d, %d participants)' % (len(s), s.pid_.nunique()))
    print('    log-odds per SD of trial position  b = %+.4f  (95%% CI %+.4f to %+.4f)  p = %.4g' % (b, lo, hi, p))
    print('    odds ratio per SD                  OR = %.3f  (%.3f to %.3f)\n'
          % (np.exp(b), np.exp(lo), np.exp(hi)))
    lines.append(('high_risk_choice_vs_session', b, lo, hi, p, len(s), s.pid_.nunique()))

if 'rt' in d.columns:
    s = d.dropna(subset=['rt', 'trial_z']).copy()
    m = smf.mixedlm('rt ~ trial_z', s, groups=s['pid_']).fit()
    b = m.params['trial_z']; p = m.pvalues['trial_z']
    se = m.bse['trial_z']
    lo, hi = b - 1.96 * se, b + 1.96 * se
    print('=== 2  response time across the session  (n=%d, %d participants)' % (len(s), s.pid_.nunique()))
    print('    seconds per SD of trial position   b = %+.4f  (95%% CI %+.4f to %+.4f)  p = %.4g\n' % (b, lo, hi, p))
    lines.append(('rt_vs_session', b, lo, hi, p, len(s), s.pid_.nunique()))

if lines:
    os.makedirs(OUT, exist_ok=True)
    pd.DataFrame(lines, columns=['model', 'estimate', 'ci_lo', 'ci_hi', 'p',
                                 'n_trials', 'n_participants']
                 ).to_csv(os.path.join(OUT, 'session_trends.csv'), index=False)
    print('wrote %s/session_trends.csv' % OUT)
