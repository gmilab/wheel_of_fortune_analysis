#!/usr/bin/env python
"""
Behavioural DDM battery.

Her terminology: "outcome/risk refers to the preceding trial, while choice, rt
and the modeled parameters refer to the current trial." So outcome = previous
outcome valence and risk = previous risk selection. In prepared_trials.csv those
are prev_outcome and prev_choice, aliased to prev_risk here so the formulas read
like hers. ':' is interaction alone, '*' is main effects plus interaction.

Her hypothesis: threshold models beat drift models, and the combined model does
not beat the threshold model once complexity is penalised.

TWO DEPARTURES FROM HER DOCUMENT, both deliberate and both reported.
1. DIC is not available in HSSM or ArviZ and is superseded by LOO, which is what
   we report, with WAIC as a second criterion.
2. Her formulas do not specify random effects. Random intercepts per participant
   on every modelled parameter by default; the winner is refit with
   --random-slopes, since a random-intercept-only model overstated a
   previous-wheel effect twentyfold in p earlier.

t is bounded below the fastest RT throughout. --free-t reproduces the unbounded
behaviour. Fits are cached and idata is written before any log-likelihood work,
so nothing discards hours of sampling.
"""
import os
os.environ.setdefault('XLA_FLAGS',
                      '--xla_force_host_platform_device_count=4')

import argparse
import sys
import time
from pathlib import Path

import pandas as pd

DATA = ('${WOF_WORK}/wof_revision/derivatives/ddm_bounded_t/'
        'prepared_trials.csv')
OUTDIR = Path('${WOF_WORK}/wof_revision/derivatives/ddm_battery_time')
MIN_RT = 0.25
BASE = ['participant_id', 'rt', 'response']
PREV = ['prev_outcome', 'prev_risk', 'trial_index', 'log_trial',
        'highly_imbalanced']

MODELS = {
    'null':          {},
    'a_out':         {'a': 'prev_outcome'},
    'a_risk':        {'a': 'prev_risk'},
    'a_out_risk':    {'a': 'prev_outcome + prev_risk'},
    'a_outXrisk':    {'a': 'prev_outcome:prev_risk'},
    'a_full':        {'a': 'prev_outcome * prev_risk'},
    'v_out':         {'v': 'prev_outcome'},
    'v_risk':        {'v': 'prev_risk'},
    'v_out_risk':    {'v': 'prev_outcome + prev_risk'},
    'v_outXrisk':    {'v': 'prev_outcome:prev_risk'},
    'v_full':        {'v': 'prev_outcome * prev_risk'},
    't_full':        {'t': 'prev_outcome * prev_risk'},
    'z_full':        {'z': 'prev_outcome * prev_risk'},
    'z_re':          {'z': ''},
    'a_time':        {'a': 'trial_index'},
    'v_time':        {'v': 'trial_index'},
    'z_time':        {'z': 'trial_index'},
    'a_time_z_re':   {'a': 'trial_index', 'z': ''},
    'a_logtime':      {'a': 'log_trial'},
    'a_logtime_z_re': {'a': 'log_trial', 'z': ''},
    'wheel_x_time':   {'v': 'wheel * trial_index', 'a': 'log_trial', 'z': ''},
    'steep_x_time':   {'v': 'highly_imbalanced * trial_index', 'a': 'log_trial', 'z': ''},
    'steep_only':     {'v': 'highly_imbalanced', 'a': 'log_trial', 'z': ''},
    'steep_nolog':    {'v': 'highly_imbalanced', 'z': ''},
    'av_full':       {'a': 'prev_outcome * prev_risk',
                      'v': 'prev_outcome * prev_risk'},
}

# Ours, kept separate so her comparison is not contaminated by a term she did
# not propose. A steep previous wheel slowed the next RT without moving choice,
# which on her reasoning is a threshold signature.
EXTRA = {
    'a_steep':       {'a': 'prev_steep'},
    'v_steep':       {'v': 'prev_steep'},
    't_steep':       {'t': 'prev_steep'},
}


def load(path, with_extra):
    p = Path(path)
    if not p.exists():
        sys.exit(f'[fatal] run prepare_ddm_data.py first: {p}')
    df = pd.read_csv(p).rename(columns={'prev_choice': 'prev_risk'})
    import math
    df['log_trial'] = (df['trial_index'] + 1).apply(math.log)
    need = BASE + PREV + (['prev_steep'] if with_extra else [])
    missing = [c for c in need if c not in df.columns]
    if missing:
        print(f'[fatal] missing {missing}')
        print(f'[info]  present: {sorted(df.columns)}')
        sys.exit(1)
    n0 = len(df)
    df = df.dropna(subset=need).copy()
    df = df[df.rt >= MIN_RT]
    for c in PREV + (['prev_steep'] if with_extra else []):
        df[c] = df[c] - df[c].mean()
    print(f'[prep] {n0} rows in, {len(df)} usable, '
          f'{df.participant_id.nunique()} participants')
    return df[need]


def build_include(spec, t_upper, free_t, slopes):
    def re(frag):
        return f'({frag}|participant_id)' if (slopes and frag) \
            else '(1|participant_id)'
    include = []
    for par in ['v', 'a']:
        frag = spec.get(par)
        terms = ['1'] + ([frag] if frag else []) + [re(frag)]
        include.append({'name': par,
                        'formula': f'{par} ~ ' + ' + '.join(terms)})
    if 'z' in spec:
        frag = spec['z']
        terms = ['1'] + ([frag] if frag else []) + [re(frag)]
        include.append({'name': 'z',
                        'formula': 'z ~ ' + ' + '.join(terms)})
    if 't' in spec:
        s = {'name': 't',
             'formula': 't ~ 1 + ' + spec['t'] + ' + ' + re(spec['t'])}
        if not free_t:
            s['bounds'] = (0.0, float(t_upper))
        include.append(s)
    elif not free_t:
        include.append({'name': 't',
                        'prior': {'name': 'Uniform', 'lower': 0.001,
                                  'upper': float(t_upper)},
                        'bounds': (0.0, float(t_upper))})
    return include


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default=DATA)
    ap.add_argument('--draws', type=int, default=2000)
    ap.add_argument('--tune', type=int, default=2000)
    ap.add_argument('--t-upper', type=float, default=None)
    ap.add_argument('--free-t', action='store_true')
    ap.add_argument('--random-slopes', action='store_true')
    ap.add_argument('--extra', action='store_true')
    ap.add_argument('--only', nargs='*', default=None)
    ap.add_argument('--tag', default='')
    ap.add_argument('--check', action='store_true')
    args = ap.parse_args()

    models = dict(MODELS)
    if args.extra:
        models.update(EXTRA)

    df = load(args.data, args.extra)
    t_upper = (args.t_upper if args.t_upper is not None
               else 0.9 * float(df.rt.min()))
    print(f'[bound] t upper {t_upper:.4f} (free_t={args.free_t}), '
          f'random_slopes={args.random_slopes}')

    names = args.only or list(models)
    unknown = [n for n in names if n not in models]
    if unknown:
        sys.exit(f'[fatal] unknown model names: {unknown}')

    if args.check:
        for n in names:
            print(f'\n=== {n} ===')
            for s in build_include(models[n], t_upper, args.free_t,
                                   args.random_slopes):
                print('   ', s)
        print(f'\n[check] {len(names)} models, data and specs OK')
        return

    import hssm
    import arviz as az

    OUTDIR.mkdir(parents=True, exist_ok=True)
    ics, diags = {}, []

    for i, name in enumerate(names, 1):
        tag = name + args.tag
        nc = OUTDIR / f'{tag}_idata.nc'
        if nc.exists():
            print(f'[{i}/{len(names)}] {tag}: cached')
            idata = az.from_netcdf(nc)
        else:
            print(f'[{i}/{len(names)}] {tag}: fitting', flush=True)
            inc = build_include(models[name], t_upper, args.free_t,
                                args.random_slopes)
            t0 = time.time()
            try:
                model = hssm.HSSM(data=df, model='ddm', include=inc)
                idata = model.sample(sampler='numpyro', chains=4,
                                     draws=args.draws, tune=args.tune,
                                     target_accept=0.9)
            except Exception as e:
                print(f'[{tag}] SAMPLING FAILED: {type(e).__name__}: {e}')
                diags.append({'model': tag, 'status': 'sampling_failed'})
                continue
            idata.to_netcdf(nc)
            print(f'[{tag}] {(time.time()-t0)/60:.1f} min -> {nc}')
            if 'log_likelihood' not in idata:
                try:
                    model.compute_log_likelihood(idata)
                    idata.to_netcdf(nc)
                except Exception as e:
                    print(f'[{tag}] log-likelihood unavailable: '
                          f'{type(e).__name__}: {e}')

        summ = az.summary(idata)
        summ.to_csv(OUTDIR / f'{tag}_summary.csv')
        mx, mn = float(summ.r_hat.max()), float(summ.ess_bulk.min())
        ok = mx <= 1.05
        print(f'[{tag}] max r_hat {mx:.3f}  min ess {mn:.0f}  '
              f'{"OK" if ok else "NOT CONVERGED"}')
        row = {'model': tag, 'status': 'ok' if ok else 'not_converged',
               'max_rhat': mx, 'min_ess': mn}
        if ok and 'log_likelihood' in idata:
            try:
                ics[tag] = az.loo(idata, pointwise=True)
                row['elpd_loo'] = float(ics[tag].elpd_loo)
                row['p_loo'] = float(ics[tag].p_loo)
                row['elpd_waic'] = float(az.waic(idata).elpd_waic)
            except Exception as e:
                print(f'[{tag}] loo/waic failed: {e}')
        diags.append(row)

    dd = pd.DataFrame(diags)
    dd.to_csv(OUTDIR / f'battery_diagnostics{args.tag}.csv', index=False)
    print('\n=== convergence ===')
    print(dd.to_string(index=False))

    if len(ics) >= 2:
        cmp = az.compare(ics, ic='loo')
        cmp.to_csv(OUTDIR / f'battery_loo_compare{args.tag}.csv')
        print('\n=== LOO comparison, converged models only ===')
        print(cmp.to_string())
        print('\n[note] non-converged models are EXCLUDED, not ranked last.')
        print(f'[note] best: {cmp.index[0]}. Refit with --random-slopes '
              f'--only {cmp.index[0]} before quoting it.')
    else:
        print('\n[warn] fewer than two comparable models')


if __name__ == '__main__':
    main()
