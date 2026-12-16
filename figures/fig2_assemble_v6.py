"""Figure 2 v6: ventral striatal activity and forgone reward.

Row 1  A  evoked response, losses against wins pooled across risk levels
       B  1-4 Hz envelope for four outcome conditions, with inset
       C  windowed contrast estimates with confidence intervals
Row 2  D  t-map, low-risk loss minus low-risk win
       E  t-map, low-risk loss minus high-risk loss
Row 3  F  window mean against the amount missed, within loss trials
       G  smallest against largest miss, paired across participants

Changes from v2, all from review comments of 28 November: the evoked
response leads and shows valence only, "feedback" becomes "outcome"
throughout, and the significant cluster is outlined in D and E.

Writes only under ${WOF_WORK}/ and overwrites no earlier version.
"""
import os, sys, glob
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy import stats
from scipy.ndimage import label as nd_label

ROOT = '${WOF_WORK}'
B    = os.path.join(ROOT, 'wof_revision', 'derivatives')
K    = '${WOF_SOURCE}/wof/analysis/striatum_only_revisedSept2026'
OUT  = os.path.join(B, 'fig2_assembled_v6')
if not os.path.realpath(OUT).startswith(ROOT + os.sep):
    sys.exit('refusing to write outside ' + ROOT)
os.makedirs(OUT, exist_ok=True)

WIN, TLIM = (-0.2, 0.2), (-0.5, 1.0)
RED, BLUE, PURPLE, GREY, INK = '#d7301f', '#2c7fb8', '#7b4f9d', '#8a8a8a', '#222'
STYLE = {'low_lose':     ('low-risk loss',  RED),
         'low_win':      ('low-risk win',   BLUE),
         'high_lose':    ('high-risk loss', PURPLE),
         'neutral_lose': ('balanced loss',  GREY)}
CELLS = list(STYLE)
STYLE['high_win'] = ('high-risk win', '#5aa9d6')
INSET = CELLS + ['high_win']
THRESH = 2.0

ERP_MEANS = os.path.join(B, 'fig2_erp_all_cond',
                         'erp_all_cond_subject_means.csv')
ERP_COUNT = os.path.join(B, 'fig2_erp_all_cond',
                         'erp_all_cond_trial_counts.csv')
LOSS3 = ['low_lose', 'high_lose', 'neutral_lose']
WIN3  = ['low_win', 'high_win', 'neutral_win']

fig = plt.figure(figsize=(11.69, 12.80))
outer = fig.add_gridspec(4, 1, hspace=0.30, left=0.065, right=0.965,
                         top=0.962, bottom=0.045)
g0 = outer[0].subgridspec(1, 3, width_ratios=[1.05, 1.0, 1.15], wspace=0.42)
g1 = outer[1].subgridspec(1, 2, width_ratios=[1.35, 1.0], wspace=0.30)
g3 = outer[3].subgridspec(1, 2, wspace=0.32)
g2 = outer[2].subgridspec(1, 2, wspace=0.32)
a_erp = fig.add_subplot(g0[0, 0])
a_tl  = fig.add_subplot(g0[0, 1])
a_tw  = fig.add_subplot(g0[0, 2])
a_env = fig.add_subplot(g1[0, 0])
a_win = fig.add_subplot(g1[0, 1])
a_t1  = fig.add_subplot(g2[0, 0])
a_t2  = fig.add_subplot(g2[0, 1])
a_e   = fig.add_subplot(g3[0, 0])
a_f   = fig.add_subplot(g3[0, 1])
ax = [a_env, a_win, a_t1, a_t2, a_e, a_f]   # v2 indices preserved

def stars(p):
    return '***' if p < .001 else '**' if p < .01 else '*' if p < .05 else ''

def missing(a, msg):
    msg = str(msg).replace('\n', ' ')[:90]
    a.axis('off')
    a.text(.5, .5, '\n'.join(msg[i:i+30] for i in range(0, len(msg), 30)),
           ha='center', va='center', fontsize=7, color='#b00')

# ------------------------------------------------- A  evoked, loss vs win
try:
    S = pd.read_csv(ERP_MEANS)
    cnt = pd.read_csv(ERP_COUNT, index_col=0).iloc[:, 0]
    S['side'] = np.where(S.condition.isin(LOSS3), 'loss',
                         np.where(S.condition.isin(WIN3), 'win', 'other'))
    S = S[S.side != 'other']
    for side, col, lab, keys in [('loss', RED, 'Loss', LOSS3),
                                 ('win', BLUE, 'Win', WIN3)]:
        s = S[(S.side == side) & S.time.between(*TLIM)]
        tw = (s.groupby(['subject', 'time'])[['sum', 'count']].sum()
              .assign(m=lambda x: x['sum'] / x['count'])['m'])
        p = tw.unstack(level=0)
        m, se = p.mean(1).values, p.sem(1).values
        n_tr = int(sum(int(cnt.get(k, 0)) for k in keys))
        a_erp.plot(p.index.values, m, color=col, lw=1.6,
                   label='%s (%d trials, n=%d)' % (lab, n_tr, p.shape[1]))
        a_erp.fill_between(p.index.values, m - se, m + se, color=col,
                           alpha=.18, lw=0)
        print('panel A, %-5s %d trials, %d participants'
              % (side, n_tr, p.shape[1]))
    a_erp.axhline(0, color='k', lw=.6)
    a_erp.axvline(0, color='k', lw=.8, ls='--')
    a_erp.set(xlabel='Time from outcome (s)', ylabel='Amplitude (µV)',
              xlim=TLIM)
    a_erp.set_title('Losses exceed wins after the outcome', fontsize=9,
                    loc='left')
    a_erp.legend(fontsize=7, frameon=False, loc='upper left')
    for s_ in ('top', 'right'):
        a_erp.spines[s_].set_visible(False)
except Exception as e:
    missing(a_erp, 'A: %s' % e)

# ------------------------------------------------------- D and E  t-maps
maps = [('tfr_lmer_low_lose_low_win.csv',
         'Low-risk loss minus low-risk win'),
        ('tfr_lmer_low_lose_high_lose.csv',
         'Low-risk loss minus high-risk loss')]
grids, lim = [], 0.0
for fn, _ in maps:
    try:
        t = pd.read_csv(os.path.join(K, fn))
        M = t.pivot_table(index='freq', columns='time', values='tstat')
        grids.append(M)
        lim = max(lim, float(np.nanpercentile(np.abs(M.values), 99)))
    except Exception as e:
        grids.append(e)
print('shared colour limit: +/- %.2f' % lim)

for i, ((fn, ttl), M) in enumerate(zip(maps, grids)):
    try:
        if isinstance(M, Exception):
            raise M
        im = ax[i + 2].pcolormesh(M.columns.values, M.index.values, M.values,
                              cmap='RdBu_r', vmin=-lim, vmax=lim,
                              shading='auto')
        # outline the largest suprathreshold cluster: the one whose p value
        # the legend reports.  Same labelling as fig3a_clusters.py.
        sup = np.abs(M.values) >= THRESH
        lab, n = nd_label(sup)
        if n:
            sizes = [int((lab == k).sum()) for k in range(1, n + 1)]
            big = int(np.argmax(sizes)) + 1
            mask = (lab == big)
            idx = np.argwhere(mask)
            f0 = M.index.values[idx[:, 0].min()]
            f1 = M.index.values[idx[:, 0].max()]
            t0 = M.columns.values[idx[:, 1].min()]
            t1 = M.columns.values[idx[:, 1].max()]
            ax[i + 2].contour(M.columns.values, M.index.values,
                              mask.astype(float), levels=[0.5],
                              colors='k', linewidths=1.0)
            print('panel %s cluster: %d cells, %.0f to %.0f Hz, '
                  '%+.3f to %+.3f s  (%d clusters total)'
                  % ('FG'[i], sizes[big - 1], f0, f1, t0, t1, n))
        ax[i + 2].axvline(0, color='k', lw=.8, ls='--')
        ax[i + 2].set(xlabel='Time from outcome (s)',
                      ylabel='Frequency (Hz)' if i == 0 else '',
                      ylim=(1, 40), xlim=(-0.5, 1.0))
        ax[i + 2].set_title(ttl, fontsize=9, loc='left')
        fig.colorbar(im, ax=ax[i + 2], fraction=.046,
                     pad=.03).set_label('t', size=8)
    except Exception as e:
        missing(ax[i + 2], '%s: %s' % ('FG'[i], e))

# ------------------------------------------------- B  envelopes + inset
try:
    SRC = os.path.join(B, 'r2_2_lmer_v2', 'envelopes.csv')
    acc = []
    for ch in pd.read_csv(SRC, chunksize=2_000_000):
        ch = ch[ch.condition.isin(INSET)]
        if len(ch):
            acc.append(ch.groupby(['subject', 'condition', 'time'])['envelope']
                         .agg(['sum', 'count']))
    E = pd.concat(acc).groupby(level=[0, 1, 2]).sum()
    E['m'] = E['sum'] / E['count']
    E = E.reset_index()
    a = ax[0]
    for cell in INSET:
        lab, col = STYLE[cell]
        p = (E[(E.condition == cell) & E.time.between(*TLIM)]
             .pivot_table(index='time', columns='subject', values='m'))
        if p.empty:
            continue
        m, se = p.mean(1).values, p.sem(1).values
        a.plot(p.index.values, m, color=col, lw=1.7,
               ls='--' if cell == 'high_win' else '-',
               label='%s (n=%d)' % (lab, p.shape[1]))
        a.fill_between(p.index.values, m - se, m + se, color=col,
                       alpha=(.10 if cell == 'high_win' else .20), lw=0)
    a.axhline(0, color='k', lw=.6)
    a.axvline(0, color='k', lw=.8, ls='--')
    a.set(xlabel='Time from outcome (s)',
          ylabel='1-4 Hz envelope (normalized)', xlim=TLIM)
    a.set_title('Low-risk losses produce the largest response',
                fontsize=9, loc='left')
    a.legend(fontsize=7, frameon=False, loc='upper right')
    _lo, _hi = a.get_ylim()

    ins = ax[1]
    rng = np.random.default_rng(0)
    short = {'low_lose': 'LL', 'low_win': 'LW', 'high_lose': 'HL',
             'neutral_lose': 'BL', 'high_win': 'HW'}
    for j, cell in enumerate(INSET):
        lab, col = STYLE[cell]
        w = (E[(E.condition == cell) & E.time.between(*WIN)]
             .groupby('subject')['m'].mean())
        ins.scatter(np.full(len(w), j) + rng.uniform(-.13, .13, len(w)), w,
                    s=26, color=col, alpha=.65, edgecolors='none')
        ins.plot([j - .27, j + .27], [w.mean()] * 2, color='k', lw=1.7)
        print('  window mean, %-15s %+.3f (n=%d)' % (lab, w.mean(), len(w)))
    ins.axhline(0, color='k', lw=.5)
    ins.set_xticks(range(len(INSET)))
    ins.set_xticklabels([short[c] for c in INSET], fontsize=9)
    ins.tick_params(labelsize=9, length=3, pad=2)
    ins.set_ylabel('1-4 Hz envelope, window mean', fontsize=10)
    ins.set_title('Window means by condition', fontsize=9, loc='left')

    try:
        _W = pd.read_csv(os.path.join(B, 'r2_2_windowed_balanced',
                                      'windowed_results.csv'))
        _W = _W[(_W.tmin.round(2) == -0.20) & (_W.tmax.round(2) == 0.20)]
        _pos = {c: k for k, c in enumerate(INSET)}
        _lo0, _hi0 = ins.get_ylim()
        _sp0 = _hi0 - _lo0
        _todo = []
        for _key in ('low_win', 'high_lose', 'neutral_lose', 'high_win'):
            _r = _W[_W.contrast.astype(str).str.contains(_key, case=False,
                                                         na=False)]
            if not _r.empty:
                _p = float(_r.iloc[0].p)
                _todo.append((_key, stars(_p) or 'ns', _p))
        if _todo:
            ins.set_ylim(_lo0, _hi0 + (0.20 + 0.16 * len(_todo)) * _sp0)
            for _lev, (_key, _mk, _p) in enumerate(_todo):
                _x0, _x1 = _pos['low_lose'], _pos[_key]
                _y = _hi0 + (0.05 + 0.16 * _lev) * _sp0
                ins.plot([_x0, _x0, _x1, _x1],
                         [_y - 0.03 * _sp0, _y, _y, _y - 0.03 * _sp0],
                         color='k', lw=0.8)
                ins.text((_x0 + _x1) / 2.0, _y + 0.01 * _sp0, _mk,
                         ha='center', va='bottom',
                         fontsize=10 if _mk != 'ns' else 8)
                print('  bracket low_lose vs %-13s %-3s (p=%.4f)'
                      % (_key, _mk, _p))
    except Exception as _e:
        print('brackets skipped: %s' % _e)
except Exception as e:
    missing(ax[0], 'B: %s' % e)

# ------------------------------------- F, G  scaling with forgone amount
try:
    SRC = os.path.join(B, 'r2_2_lmer_v2', 'envelopes.csv')
    keep = ['low_win', 'low_lose', 'high_win', 'high_lose']
    acc = []
    for ch in pd.read_csv(SRC, chunksize=2_000_000):
        ch = ch[ch.condition.isin(keep) & ch.time.between(*WIN)]
        if len(ch):
            acc.append(ch.groupby(['subject', 'session', 'trial'])['envelope']
                         .agg(['sum', 'count']))
    T = pd.concat(acc).groupby(level=[0, 1, 2]).sum()
    T['env'] = T['sum'] / T['count']
    T = T.reset_index()
    tt = pd.read_csv(os.path.join(B, 'trial_table', 'trial_table.csv'))
    T = T.merge(tt[['subject', 'session', 'trial', 'reward_foregone', 'won']],
                on=['subject', 'session', 'trial'], how='inner')
    L = T[T.won == 0].copy()
    print('panel F: %d loss trials, %d participants'
          % (len(L), L.subject.nunique()))

    g = L.groupby(['subject', 'reward_foregone'])['env'].mean().reset_index()
    cell = g.groupby('reward_foregone')['env'].agg(['mean', 'sem', 'size'])
    print(cell.to_string())
    ax[4].errorbar(cell.index, cell['mean'], yerr=cell['sem'], fmt='-o',
                   color=INK, lw=1.8, ms=6, capsize=3)
    ax[4].axhline(0, color='k', lw=.6)
    ax[4].set(xlabel='Amount missed (points)',
              ylabel='1-4 Hz envelope, window mean')
    ax[4].set_title('Amount missed is set by which option was declined',
                    fontsize=9, loc='left')

    sm, lg = L.reward_foregone.min(), L.reward_foregone.max()
    w = (L[L.reward_foregone.isin([sm, lg])]
         .groupby(['subject', 'reward_foregone'])['env'].mean()
         .unstack().dropna())
    for _, r in w.iterrows():
        ax[5].plot([0, 1], [r[sm], r[lg]], color='0.7', lw=.9, zorder=1)
    ax[5].scatter(np.zeros(len(w)), w[sm], s=22, color=BLUE, zorder=2)
    ax[5].scatter(np.ones(len(w)), w[lg], s=22, color=RED, zorder=2)
    t_, p_ = stats.ttest_rel(w[lg], w[sm])
    ax[5].plot([-.15, .15], [w[sm].mean()] * 2, color='k', lw=2.4, zorder=3)
    ax[5].plot([.85, 1.15], [w[lg].mean()] * 2, color='k', lw=2.4, zorder=3)
    ax[5].axhline(0, color='k', lw=.6)
    ax[5].set_xticks([0, 1])
    ax[5].set_xticklabels(['missed %g' % sm, 'missed %g' % lg], fontsize=8.5)
    ax[5].set_xlim(-.4, 1.4)
    ax[5].set(ylabel='window mean (normalized)')
    _mk = stars(p_)
    if _mk:
        _lo5, _hi5 = ax[5].get_ylim()
        _sp = _hi5 - _lo5
        _yb = _hi5 - 0.07 * _sp
        ax[5].plot([0, 0, 1, 1],
                   [_yb - 0.02 * _sp, _yb, _yb, _yb - 0.02 * _sp],
                   color='k', lw=1.0, zorder=4)
        ax[5].text(0.5, _yb + 0.01 * _sp, _mk, ha='center', va='bottom',
                   fontsize=11, zorder=4)
        ax[5].set_ylim(_lo5, _hi5 + 0.10 * _sp)
    ax[5].set_title('Smallest versus largest miss', fontsize=9, loc='left')
    print('panel G: n=%d, means %.3f and %.3f, t=%.3f, p=%.4f  %s'
          % (len(w), w[sm].mean(), w[lg].mean(), t_, p_, _mk or 'ns'))
except Exception as e:
    missing(ax[4], 'F: %s' % e)
    missing(ax[5], 'G: %s' % e)

# --------------------------------------- B and C  per-condition TFR maps
try:
    _npz = os.path.join(B, 'tfr_cluster_by_outcome', 'subject_maps.npz')
    _D = np.load(_npz)
    _fr, _tmz = _D['freqs'], _D['times']
    _M = {'loss': _D['loss'].mean(axis=0), 'win': _D['win'].mean(axis=0)}
    _zl = max(float(np.nanpercentile(np.abs(_M[k]), 99)) for k in _M)
    print('panels B and C colour limit: +/- %.2f' % _zl)
    for _a, _k, _ttl, _L in ((a_tl, 'loss', 'Loss', 'B'),
                             (a_tw, 'win', 'Win', 'C')):
        _im = _a.pcolormesh(_tmz, _fr, _M[_k], cmap='RdBu_r',
                            vmin=-_zl, vmax=_zl, shading='auto')
        _t = np.nan_to_num(stats.ttest_1samp(_D[_k], 0.0, axis=0).statistic,
                           nan=0.0)
        _lab, _n = nd_label(np.abs(_t) >= THRESH)
        if _n:
            _sz = [int((_lab == j).sum()) for j in range(1, _n + 1)]
            _b = int(np.argmax(_sz)) + 1
            _a.contour(_tmz, _fr, (_lab == _b).astype(float), levels=[0.5],
                       colors='k', linewidths=1.0)
            _ix = np.argwhere(_lab == _b)
            print('panel %s cluster: %d cells, %.0f to %.0f Hz, '
                  '%+.3f to %+.3f s  (%d clusters total)'
                  % (_L, _sz[_b - 1], _fr[_ix[:, 0].min()],
                     _fr[_ix[:, 0].max()], _tmz[_ix[:, 1].min()],
                     _tmz[_ix[:, 1].max()], _n))
        _a.axvline(0, color='k', lw=.8, ls='--')
        _a.set(xlabel='Time from outcome (s)',
               ylabel='Frequency (Hz)' if _L == 'B' else '',
               ylim=(1, 40), xlim=TLIM)
        _a.set_title(_ttl, fontsize=9, loc='left')
    fig.colorbar(_im, ax=a_tw, fraction=.046,
                 pad=.03).set_label('Normalized power (z)', size=8)
except Exception as e:
    missing(a_tl, 'B: %s' % e)
    missing(a_tw, 'C: %s' % e)

for a_, L_ in zip([a_erp, a_tl, a_tw, a_env, a_win, a_t1, a_t2, a_e, a_f], 'ABCDEFGHI'):
    a_.text(-0.08, 1.06, L_, transform=a_.transAxes,
            fontsize=12, fontweight='bold', va='top')

for e in ('pdf', 'png'):
    fig.savefig(os.path.join(OUT, 'fig2_assembled_v6.' + e),
                dpi=300 if e == 'png' else None)
print('\nwrote fig2_assembled_v6.{pdf,png} in %s' % OUT)
