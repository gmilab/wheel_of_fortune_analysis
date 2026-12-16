"""Draw functions for Figure 3 panels B and D.

B: VS beta envelope by choice, from the long-format per-subject epoch files
   in BETA_DIR (time, condition, epoch, amplitude_envelope_normalized,
   subject, session). The condition column already distinguishes choosing
   the low-risk from the high-risk option, so no trial table is needed.
D: drift posterior density from posterior_draws.csv, since arviz is absent
   from the seeg_analysis environment.
"""
import ast, glob, os
import numpy as np, pandas as pd

ROOT = '${WOF_WORK}'
B    = os.path.join(ROOT, 'wof_revision', 'derivatives')
PBC  = os.path.join(ROOT, 'wof_revision', 'scripts', 'plot_beta_choice.py')
TLIM = (-0.5, 1.0)
WIN  = (-0.12, 0.0)

PAIRS = [('low_spinner', 'high_spinner'),
         ('low_selection', 'high_selection')]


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


def _col(df, cands, label):
    for c in cands:
        for col in df.columns:
            if col.lower() == c:
                return col
    raise RuntimeError('no %s column; have %s' % (label, list(df.columns)))


def panel_b(ax, ins_ax=None):
    beta_dir = _consts(PBC)['BETA_DIR']
    files = sorted(glob.glob(os.path.join(
        beta_dir, '*_striatum_betaband_epochs.csv')))
    if not files:
        raise RuntimeError('no epoch files under %s' % beta_dir)

    frames, ntrials, trio = [], {}, None
    for f in files:
        d = pd.read_csv(f)
        if 'session' in d.columns:
            d = d[d.session == d.session.min()]
        ct = _col(d, ['time'], 'time')
        cc = _col(d, ['condition'], 'condition')
        cv = _col(d, ['amplitude_envelope_normalized', 'envelope',
                      'amplitude'], 'value')
        ce = _col(d, ['epoch', 'trial', 'epoch_uid'], 'epoch')
        cs = _col(d, ['subject', 'participant'], 'subject')
        if trio is None:
            have = set(d[cc].unique())
            for suffix in ('spinner', 'selection'):
                cand = [c for c in ('low_%s' % suffix, 'neutral_%s' % suffix,
                                    'high_%s' % suffix) if c in have]
                if len([c for c in cand if not c.startswith('neutral')]) == 2:
                    trio = cand
                    break
            if trio is None:
                raise RuntimeError('no choice conditions; have %s'
                                   % sorted(have))
            print('panel B: using %s' % ', '.join(trio))
        d = d[d[cc].isin(trio)]
        if d.empty:
            continue
        for k, v in d.groupby(cc)[ce].nunique().items():
            ntrials[k] = ntrials.get(k, 0) + int(v)
        frames.append(d.groupby([cs, cc, ct])[cv].mean()
                       .rename('v').reset_index()
                       .rename(columns={cs: 'subject', cc: 'condition',
                                        ct: 'time'}))

    A = pd.concat(frames, ignore_index=True)
    A = A[A['time'].between(*TLIM)]
    style = {'low': ('low-risk', '#2c7fb8'),
             'neutral': ('balanced', '#7a7a7a'),
             'high': ('high-risk', '#d7301f')}
    for k in trio:
        lab, col = style[k.split('_')[0]]
        p = (A[A['condition'] == k]
             .pivot_table(index='time', columns='subject', values='v'))
        if p.empty:
            continue
        m, se = p.mean(1).values, p.sem(1).values
        ax.plot(p.index.values, m, color=col, lw=1.6,
                label='%s (%d trials)' % (lab, ntrials.get(k, 0)))
        ax.fill_between(p.index.values, m - se, m + se, color=col,
                        alpha=.20, lw=0)
        print('  %-15s %4d trials, %2d participants'
              % (lab, ntrials.get(k, 0), p.shape[1]))
    ax.axhline(0, color='k', lw=.6)
    ax.axvline(0, color='k', lw=.8, ls='--')
    ax.set(xlabel='Time from selection (s)',
           ylabel='VS beta envelope (normalized)', xlim=TLIM)
    ax.set_title('Beta rises before low-risk selections', fontsize=9, loc='left')
    ax.legend(fontsize=7, frameon=False, loc='upper right')

    if ins_ax is None:
        # make room below the traces so the inset cannot cover data
        _lo, _hi = ax.get_ylim()
        ax.set_ylim(_lo - 0.55 * (_hi - _lo), _hi)

    try:
        ins = ins_ax if ins_ax is not None else ax.inset_axes(
            [0.63, 0.05, 0.34, 0.33])
        _fs = 7 if ins_ax is None else 9
        rng = np.random.default_rng(0)
        short = {'low': 'low-risk', 'neutral': 'balanced', 'high': 'high-risk'}
        for i, k in enumerate(trio):
            lab, col = style[k.split('_')[0]]
            w = (A[(A['condition'] == k) & A['time'].between(*WIN)]
                 .groupby('subject')['v'].mean())
            ins.scatter(np.full(len(w), i) + rng.uniform(-.12, .12, len(w)),
                        w, s=(11 if ins_ax is None else 26), color=col,
                        alpha=.65, edgecolors='none')
            ins.plot([i - .26, i + .26], [w.mean()] * 2, color='k', lw=1.8)
            print('  window mean, %-14s %+.3f' % (lab, w.mean()))
        ins.axhline(0, color='k', lw=.5)
        ins.set_xticks(range(len(trio)))
        ins.set_xticklabels([short[k.split('_')[0]] for k in trio],
                            fontsize=_fs)
        ins.tick_params(labelsize=_fs, length=2 if ins_ax is None else 3,
                        pad=1 if ins_ax is None else 2)
        ins.set_ylabel('VS beta envelope, window mean', fontsize=_fs + 1)
        if ins_ax is not None:
            ins.set_title('Window means by selection', fontsize=9,
                          loc='left')
        try:
            _wc = pd.read_csv(os.path.join(B, 'beta_window_contrasts',
                                           'window_contrasts.csv'))
            _pos = {k: i for i, k in enumerate(trio)}

            def _stars(pv):
                return ('***' if pv < .001 else '**' if pv < .01
                        else '*' if pv < .05 else 'ns')

            _todo = []
            for _, _r in _wc.iterrows():
                _a, _b = str(_r['contrast']).split('_vs_')
                if _a in _pos and _b in _pos:
                    _todo.append((abs(_pos[_a] - _pos[_b]), _pos[_a],
                                  _pos[_b], _stars(float(_r['p'])),
                                  float(_r['p'])))
            _todo.sort()
            if _todo:
                _lo1, _hi1 = ins.get_ylim()
                _sp1 = _hi1 - _lo1
                ins.set_ylim(_lo1, _hi1 + (0.18 + 0.16 * len(_todo)) * _sp1)
                for _lv, (_s_, _x0, _x1, _mk, _pv) in enumerate(_todo):
                    _y = _hi1 + (0.04 + 0.16 * _lv) * _sp1
                    ins.plot([_x0, _x0, _x1, _x1],
                             [_y - 0.03 * _sp1, _y, _y, _y - 0.03 * _sp1],
                             color='k', lw=0.8)
                    ins.text((_x0 + _x1) / 2.0, _y + 0.01 * _sp1, _mk,
                             ha='center', va='bottom',
                             fontsize=(_fs + 1) if _mk != 'ns' else (_fs - 1))
                    print('  bracket x%d vs x%d: %-3s (p=%.6f)'
                          % (_x0, _x1, _mk, _pv))
        except Exception as _e2:
            print('  brackets skipped: %s' % _e2)
    except Exception as _e:
        print('  inset skipped: %s' % _e)


def panel_d(ax):
    from scipy.stats import gaussian_kde
    f = os.path.join(B, 'ddm_beta', 'posterior_draws.csv')
    if not os.path.isfile(f):
        raise RuntimeError('posterior_draws.csv missing')
    x = pd.read_csv(f)['v_beta_z'].values
    lo, hi = np.percentile(x, [2.5, 97.5])
    grid = np.linspace(x.min(), x.max(), 400)
    dens = gaussian_kde(x)(grid)
    ax.plot(grid, dens, color='#d7301f', lw=1.4)
    ax.fill_between(grid, dens, color='#d7301f', alpha=.18, lw=0)
    m = (grid >= lo) & (grid <= hi)
    ax.fill_between(grid[m], dens[m], color='#d7301f', alpha=.35, lw=0)
    ax.axvline(0, color='k', lw=.8, ls='--')
    ax.set_yticks([])
    ax.set(xlabel='Effect on drift rate', ylabel='Posterior density')
    ax.set_title('Beta lowers the drift rate', fontsize=9,
                 loc='left')
    print('panel D: v_beta_z %.3f [%.3f, %.3f], %.1f%% of draws below zero'
          % (x.mean(), lo, hi, 100 * (x < 0).mean()))


def _beta_range():
    for f in (sorted(glob.glob(os.path.join(B, 'ddm_bounded_t', '*.csv'))) +
              sorted(glob.glob(os.path.join(B, 'trial_table', '*.csv')))):
        try:
            h = pd.read_csv(f, nrows=0)
        except Exception:
            continue
        c = [x for x in h.columns if x.lower() in ('beta_z', 'betaz')]
        if c:
            v = pd.read_csv(f, usecols=c)[c[0]].dropna().values
            lo, hi = np.percentile(v, [1, 99])
            print('panel E: beta %.2f to %.2f (1st-99th pct; raw %.2f to '
                  '%.2f) from %s'
                  % (lo, hi, v.min(), v.max(), os.path.basename(f)))
            return float(lo), float(hi)
    print('panel E: falling back to beta range -1.8 to 3.2')
    return -1.8, 3.2


def panel_e(ax):
    d = pd.read_csv(os.path.join(B, 'ddm_beta', 'posterior_draws.csv'))
    need = ['v_Intercept', 'v_beta_z', 'v_highly_imbalanced']
    gone = [c for c in need if c not in d.columns]
    if gone:
        raise RuntimeError('posterior_draws.csv lacks %s' % gone)
    x = np.linspace(*_beta_range(), num=120)
    b0 = d['v_Intercept'].values[:, None]
    bb = d['v_beta_z'].values[:, None]
    bi = d['v_highly_imbalanced'].values[:, None]
    for imb, col, lab in [(0, '#1b9e77', '67/33 wheels'),
                          (1, '#7570b3', '90/10 wheels')]:
        D = b0 + imb * bi + bb * x[None, :]
        lo, hi = np.percentile(D, [2.5, 97.5], axis=0)
        ax.plot(x, D.mean(0), color=col, lw=1.8, label=lab)
        ax.fill_between(x, lo, hi, color=col, alpha=.18, lw=0)
        print('  %-14s drift %+.3f at beta %.1f to %+.3f at beta %.1f'
              % (lab, D.mean(0)[0], x[0], D.mean(0)[-1], x[-1]))
    ax.axhline(0, color='k', lw=.6)
    ax.set(xlabel='Pre-selection VS beta (SD within participant)',
           ylabel='Drift rate')
    ax.set_title('Drift across the observed beta range', fontsize=9,
                 loc='left')
    ax.legend(fontsize=7, frameon=False, loc='upper right')
