import os, glob
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import pearsonr, spearmanr
from sklearn.decomposition import PCA
matplotlib.rcParams['pdf.fonttype'] = 42
matplotlib.rcParams['ps.fonttype'] = 42

B = '${WOF_WORK}/wof_revision/derivatives'
S = os.path.join(B, 'nmf_summary')
FS = float(os.environ.get('FS', '9'))
NPC = 3
RMIN = float(os.environ.get('RMIN', '0.5'))
COMPS = [('low_win_lose', 'Low-risk outcome', '#2b6cb0', '-', 'o'),
         ('high_spinner_low_spinner', 'Risk selection', '#c05621', '--', 's')]
HEAD = {'low_win_lose':
        'Low-risk outcome contrast, win versus loss (44 regions)',
        'high_spinner_low_spinner':
        'Risk selection contrast, low versus high risk (38 regions)'}
WINBOX = {'low_win_lose': (1, 4, -0.05, 0.2),
          'high_spinner_low_spinner': (19, 25, -0.12, 0.0)}
REPORTED = {'low_win_lose': 2, 'high_spinner_low_spinner': 3}
STR = ('N_Acc_L', 'Caudate_L', 'Putamen_L')


def clean(ix):
    return [str(i).replace('tfr_lmer_', '').replace('.csv', '') for i in ix]


def anygrid(comp):
    fs = sorted(glob.glob(os.path.join(B, 'region_specific_tfr_lmers', comp,
                                       'tfr_lmer_*.csv')))
    return pd.read_csv(fs[0]).pivot(index='freq', columns='time',
                                    values='tstat')


def onegrid(comp, roi):
    f = os.path.join(B, 'region_specific_tfr_lmers', comp,
                     'tfr_lmer_%s.csv' % roi)
    if not os.path.exists(f):
        return None
    return pd.read_csv(f).pivot(index='freq', columns='time', values='tstat')


mos = [['a', 'a', 'a', 'b', 'b', 'b'],
       ['c1', 'c1', 'c2', 'c2', 'c3', 'c3'],
       ['d1', 'd1', 'd2', 'd2', 'd3', 'd3']]
fig, AX = plt.subplot_mosaic(mos, figsize=(7.4, 8.6),
                             gridspec_kw=dict(hspace=0.95, wspace=0.45))

PCS = {}
for comp, lab, col, ls, mk in COMPS:
    X = np.load(os.path.join(B, 'nmf_rerun_Oct2026', comp, 'X_signed.npy'))
    m = PCA(n_components=min(X.shape)).fit(X)
    c = np.cumsum(m.explained_variance_ratio_)
    k90 = int(np.argmax(c >= 0.90)) + 1
    AX['a'].plot(np.arange(1, min(X.shape) + 1), c, color=col, lw=1.4,
                 label='%s (%d regions, 90%% at %d)' % (lab, X.shape[0], k90))
    AX['a'].plot([k90], [c[k90 - 1]], 'o', color=col, ms=4)
    PCS[comp] = (X, m)
AX['a'].axhline(0.90, color='0.5', lw=0.8, ls='--')
AX['a'].set_xlabel('Principal components', fontsize=FS)
AX['a'].set_ylabel('Cumulative variance explained', fontsize=FS)
AX['a'].set_ylim(0, 1.02)
AX['a'].legend(fontsize=FS - 2, frameon=False, loc='lower right')

nm = pd.read_csv(os.path.join(S, 'nmf_k_sweep.csv'))
pcv = pd.read_csv(os.path.join(S, 'pca_on_xnn.csv'))
V = {}
for comp, lab, col, ls, mk in COMPS:
    a = nm[nm.contrast == comp].sort_values('k')
    b = pcv[pcv.contrast == comp].sort_values('k')
    V[comp] = (a.set_index('k').frac_explained * 100,
               b.set_index('k').frac_explained * 100)
    AX['b'].fill_between(a.k.values, a.frac_explained.values * 100,
                         b.frac_explained.values * 100,
                         color=col, alpha=0.10, lw=0)
    AX['b'].plot(a.k, a.frac_explained * 100, ls=ls, marker=mk, color=col,
                 lw=1.4, ms=4, label='%s, NMF' % lab)
    AX['b'].plot(b.k, b.frac_explained * 100, ls=ls, marker=mk, color=col,
                 lw=1.4, ms=4, mfc='white', label='%s, PCA' % lab)
for comp, k, tag in (('low_win_lose', 3, 'PCA - NMF\n%.1f points'),
                     ('high_spinner_low_spinner', 6, '%.1f points')):
    lo, hi = V[comp][0][k], V[comp][1][k]
    AX['b'].annotate('', xy=(k, hi), xytext=(k, lo),
                     arrowprops=dict(arrowstyle='<->', color='k', lw=0.9))
    AX['b'].text(k - 0.18, (lo + hi) / 2, tag % (hi - lo),
                 fontsize=FS - 2, va='center', ha='right')
AX['b'].set_xlim(0.4, 6.3)
AX['b'].set_xticks(range(1, 7))
AX['b'].set_xlabel('Number of components', fontsize=FS)
AX['b'].set_ylabel('Input reconstructed (%)', fontsize=FS)
AX['b'].legend(fontsize=FS - 3, frameon=False, loc='upper left')

PANEL = {}
for comp, lab, col, ls, mk in COMPS:
    X, m = PCS[comp]
    d = os.path.join(B, 'nmf_rerun_Oct2026', comp)
    W = pd.read_csv(os.path.join(d, 'region_motif_weights.csv'), index_col=0)
    W.index = clean(W.index)
    Hp = np.load(os.path.join(d, 'H_pos.npy'))
    Hn = np.load(os.path.join(d, 'H_neg.npy'))
    Hs = (Hp - Hn).reshape(Hp.shape[0], -1)
    g = anygrid(comp)
    nf, nt = g.shape
    ext = [float(g.columns.min()), float(g.columns.max()),
           float(g.index.min()), float(g.index.max())]
    probe = next((r for r in W.index if onegrid(comp, r) is not None), None)
    best = 'C'
    if probe is not None:
        pg = onegrid(comp, probe).values
        row = X[list(W.index).index(probe)]
        rc = abs(np.corrcoef(pg.flatten(order='C'), row)[0, 1])
        rf = abs(np.corrcoef(pg.flatten(order='F'), row)[0, 1])
        best = 'C' if rc >= rf else 'F'
        print('%s order check on %s: C %.3f, F %.3f, using %s'
              % (comp, probe, rc, rf, best))
    R = np.array([[abs(np.corrcoef(m.components_[j], Hs[k])[0, 1])
                   for k in range(Hs.shape[0])] for j in range(NPC)])
    match = []
    for j in range(NPC):
        k = int(np.argmax(R[j]))
        match.append((k + 1, float(R[j][k])))
        print('  PC%d closest motif %d, |r| %.3f%s'
              % (j + 1, k + 1, R[j][k],
                 '' if R[j][k] >= RMIN else '   (below %.2f, no close motif)'
                 % RMIN))
    rm = REPORTED[comp]
    jbest = int(np.argmax(R[:, rm - 1]))
    w = W.values[:, rm - 1].astype(float)
    p = m.transform(X)[:, jbest].astype(float)
    if pearsonr(w, p)[0] < 0:
        p = -p
    pr, sr = pearsonr(w, p)[0], spearmanr(w, p)[0]
    wmax = float(w.max())
    k5 = w > 0.05 * wmax
    pr5, sr5 = pearsonr(w[k5], p[k5])[0], spearmanr(w[k5], p[k5])[0]
    print('  reported motif %d vs PC%d: all n=%d Pearson %+.3f Spearman %+.3f'
          % (rm, jbest + 1, len(w), pr, sr))
    print('      weight >5%% of max: n=%d Pearson %+.3f Spearman %+.3f'
          % (int(k5.sum()), pr5, sr5))
    PANEL[comp] = dict(m=m, nf=nf, nt=nt, ext=ext, best=best, match=match,
                       idx=list(W.index), w=w, p=p, pr=pr, sr=sr,
                       pr5=pr5, sr5=sr5, k5=k5, wmax=wmax,
                       rm=rm, jbest=jbest + 1)

allc = np.concatenate([PANEL[c]['m'].components_[:NPC].ravel()
                       for c, *_ in COMPS])
VG = float(np.nanpercentile(np.abs(allc), 99))
print('shared colour limit +/- %.4g' % VG)

for (comp, lab, col, ls, mk), pre in zip(COMPS, ('c', 'd')):
    P = PANEL[comp]
    for j in range(NPC):
        a = AX['%s%d' % (pre, j + 1)]
        M = P['m'].components_[j].reshape(P['nf'], P['nt'], order=P['best'])
        im = a.imshow(M, aspect='auto', origin='lower', extent=P['ext'],
                      cmap='RdBu_r', vmin=-VG, vmax=VG)
        a.axvline(0, color='k', lw=0.8, ls='--')
        f0, f1, t0, t1 = WINBOX[comp]
        a.add_patch(plt.Rectangle((t0, f0), t1 - t0, f1 - f0, fill=False,
                                  edgecolor='k', lw=1.2, ls=':'))
        mo, r = P['match'][j]
        pct = P['m'].explained_variance_ratio_[j] * 100
        ttl = ('PC%d (%.1f%%)  motif %d, r=%.2f' % (j + 1, pct, mo, r)
               if r >= RMIN else
               'PC%d (%.1f%%)  no close motif' % (j + 1, pct))
        a.set_title(ttl, fontsize=FS - 2)
        a.set_xlabel('Time (s)', fontsize=FS - 1)
        a.set_xticks([-1, 0, 1])
        a.set_yticks([1, 10, 20, 30, 40])
        if j == 0:
            a.set_ylabel('Frequency (Hz)', fontsize=FS - 1)
        else:
            a.set_yticklabels([])
        a.tick_params(labelsize=FS - 2)
    AX['%s1' % pre].text(0.0, 1.42, '%s   %s' % (pre, HEAD[comp]),
                         transform=AX['%s1' % pre].transAxes,
                         fontsize=FS, va='bottom', ha='left')
    cb = fig.colorbar(im, ax=[AX['%s1' % pre], AX['%s2' % pre],
                              AX['%s3' % pre]], fraction=0.022, pad=0.02)
    cb.ax.tick_params(labelsize=FS - 2)
    cb.set_label('PCA loading (shared scale)', fontsize=FS - 2)

for k, letter in (('a', 'a'), ('b', 'b')):
    AX[k].text(-0.30, 1.06, letter, transform=AX[k].transAxes,
               fontsize=FS + 2, va='bottom', ha='left')
for k in AX:
    for sp in ['top', 'right']:
        AX[k].spines[sp].set_visible(False)

for e in ['pdf', 'png', 'svg']:
    fig.savefig(os.path.join(S, 'FigS2_full.%s' % e),
                bbox_inches='tight', dpi=300 if e == 'png' else None)
print('wrote FigS2_full.{pdf,png,svg} in', S)
