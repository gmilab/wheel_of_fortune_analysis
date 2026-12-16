#!/usr/bin/env python
"""
ddm_hssm_beta_simple refitted with non-decision time bounded below the
fastest RT. Everything else is identical.

WHY. Across every HSSM fit so far t lands at 0.385 to 0.519 s against a fastest
RT of 0.200 s, with ess_bulk of 6 to 95 out of 8000. t is effectively
unidentified, which is why r_hat crossing 1.05 has looked near-random across
models (beta_simple passed at 1.03, a simpler null failed at 1.56). The
posterior predictive check showed the model is adequate overall, with a heavy
right tail, so this is a misspecification signal rather than a contradiction.

THE QUESTION. Does the beta effect on drift, -0.123 [-0.192, -0.053], survive
once t is pinned inside the range the data allow?

HOW TO READ IT. If t sits comfortably inside the bound and the drift estimate
is unchanged, the earlier result stands and t was just noise. If t presses
against the upper bound, the bound is doing the work and the drift estimate is
conditional on it, so report it beside the unbounded fit rather than instead of
it. The script says which of those happened.

Writes to derivatives/ddm_bounded_t/. Touches nothing that exists.
"""
import os
os.environ.setdefault('XLA_FLAGS',
                      '--xla_force_host_platform_device_count=4')

import argparse
import sys

import pandas as pd

DATA = ('${WOF_WORK}/wof_revision/derivatives/ddm_bounded_t/'
        'prepared_trials.csv')
OUTDIR = '${WOF_WORK}/wof_revision/derivatives/ddm_bounded_t'
MIN_RT = 0.2
COLS = ['rt', 'response', 'beta_z', 'highly_imbalanced', 'participant_id']

_ap = argparse.ArgumentParser()
_ap.add_argument('--data', default=DATA)
_ap.add_argument('--draws', type=int, default=2000)
_ap.add_argument('--tune', type=int, default=2000)
_ap.add_argument('--t-upper', type=float, default=None,
                 help='hard upper bound on t. default 0.9 * fastest RT')
_ap.add_argument('--free-t', action='store_true',
                 help='no bound, to reproduce the original fit here')
_ap.add_argument('--tag', default='')
_ap.add_argument('--check', action='store_true')
_A = _ap.parse_args()


def _out(name):
    real = os.path.realpath(OUTDIR)
    if not real.startswith('${WOF_WORK}/'):
        sys.exit("refusing to write outside the working tree")
    os.makedirs(real, exist_ok=True)
    return os.path.join(real, name)


def load():
    if not os.path.exists(_A.data):
        sys.exit('[fatal] run prepare_ddm_data.py first: ' + _A.data)
    d = pd.read_csv(_A.data)
    missing = [c for c in COLS if c not in d.columns]
    if missing:
        sys.exit(f'[fatal] prepared file missing {missing}')
    d = d.dropna(subset=COLS)
    d = d[d.rt >= MIN_RT]
    print(f'[data] {len(d)} trials, {d.participant_id.nunique()} participants')
    print(f'[data] rt min {d.rt.min():.3f}  median {d.rt.median():.3f}')
    print(f'[data] high-risk choices {(d.response == 1).mean():.3f}')
    return d[COLS]


def main():
    data = load()
    t_upper = (_A.t_upper if _A.t_upper is not None
               else 0.9 * float(data.rt.min()))
    if not _A.free_t and t_upper >= data.rt.min():
        sys.exit('[fatal] t_upper must sit below the fastest RT')

    include = [
        {'name': 'v',
         'formula': 'v ~ 1 + beta_z + highly_imbalanced + (1|participant_id)'},
        {'name': 'a', 'formula': 'a ~ 1 + (1|participant_id)'},
    ]
    if not _A.free_t:
        include.append({'name': 't',
                        'prior': {'name': 'Uniform', 'lower': 0.001,
                                  'upper': float(t_upper)},
                        'bounds': (0.0, float(t_upper))})
        print(f'[bound] t ~ Uniform(0.001, {t_upper:.4f}), '
              f'fastest RT {data.rt.min():.3f}')
    else:
        print('[bound] none, t is free')

    for spec in include:
        print('[model]', spec)
    if _A.check:
        print('[check] data and model spec OK, stopping before sampling')
        return

    import hssm
    import arviz as az

    model = hssm.HSSM(data=data, model='ddm', include=include)
    print('\nFitting, 20-60 min on CPU ...', flush=True)
    idata = model.sample(sampler='numpyro', chains=4, draws=_A.draws,
                         tune=_A.tune, target_accept=0.9)

    nc = _out(f'hssm_beta_boundedt_idata{_A.tag}.nc')
    idata.to_netcdf(nc)
    print('[saved] ' + nc)

    summ = az.summary(idata, hdi_prob=0.95)
    post = idata.posterior
    summ['P(<0)'] = [float((post[v] < 0).mean()) if v in post else float('nan')
                     for v in summ.index]
    summ.to_csv(_out(f'hssm_beta_boundedt_summary{_A.tag}.csv'))

    show = [v for v in ['v_Intercept', 'v_beta_z', 'v_highly_imbalanced',
                        'a_Intercept', 't', 'z'] if v in summ.index]
    cols = [c for c in ['mean', 'sd', 'hdi_2.5%', 'hdi_97.5%', 'P(<0)',
                        'r_hat', 'ess_bulk'] if c in summ.columns]
    print('\nPosterior summary')
    print('-' * 78)
    print(summ.loc[show, cols].round(3).to_string())

    bad = summ[summ.r_hat > 1.05]
    print(f'\n[diag] {len(bad)} parameters with r_hat > 1.05')
    if len(bad):
        print(bad[['mean', 'r_hat', 'ess_bulk']].round(3).to_string())

    print('\n[compare] unbounded fit gave v_beta_z = -0.123 '
          '[-0.192, -0.053]')
    if 'v_beta_z' in summ.index:
        r = summ.loc['v_beta_z']
        print(f'[compare] bounded fit gives   v_beta_z = {r["mean"]:+.3f} '
              f'[{r["hdi_2.5%"]:+.3f}, {r["hdi_97.5%"]:+.3f}], '
              f'P(<0) = {r["P(<0)"]:.3f}, ess {r["ess_bulk"]:.0f}')

    if not _A.free_t and 't' in summ.index:
        tm = float(summ.loc['t', 'mean'])
        print(f'\n[t] posterior mean {tm:.4f}, bound {t_upper:.4f}, '
              f'ess {summ.loc["t", "ess_bulk"]:.0f}')
        if tm > 0.97 * t_upper:
            print('[t] PRESSED AGAINST THE BOUND. The bound is carrying the '
                  'estimate, so the drift coefficient is conditional on it. '
                  'Report it next to the unbounded fit, not in place of it.')
        else:
            print('[t] sits inside the bound, so t is now identified and the '
                  'drift estimate can be read on its own.')


if __name__ == '__main__':
    main()
