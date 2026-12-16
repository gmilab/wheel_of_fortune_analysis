import os, sys
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
matplotlib.rcParams.update({'pdf.fonttype': 42, 'ps.fonttype': 42,
    'font.family': 'sans-serif',
    'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans']})
import matplotlib.pyplot as plt
import matplotlib.image as mpimg

C = sys.argv[1] if len(sys.argv) > 1 else 'low_win_lose'
D = '${WOF_WORK}/wof_revision/derivatives'
NMF = os.path.join(D, 'nmf_rerun_Oct2026', C)
OUT = os.path.join(D, 'nmf_summary')
LAB = {'high_spinner_low_spinner': ('low-risk selection', 'high-risk selection',
                                    'choice', 'positive = low-risk greater'),
       'low_win_lose': ('low-risk win', 'low-risk loss', 'feedback',
                        'negative = loss greater than win'),
       'high_win_lose': ('high-risk win', 'high-risk loss', 'feedback',
                         'negative = loss greater than win'),
       'high_lose_low_lose': ('low-risk loss', 'high-risk loss', 'feedback',
                              'positive = low-risk greater'),
       'high_win_low_win': ('low-risk win', 'high-risk win', 'feedback',
                            'positive = low-risk greater')}
posL, negL, ev, signtxt = LAB[C]

X = np.load(os.path.join(NMF, 'X_nn.npy'))
Hp = np.load(os.path.join(NMF, 'H_pos.npy'))
Hn = np.load(os.path.join(NMF, 'H_neg.npy'))
W = pd.read_csv(os.path.join(NMF, 'region_motif_weights_substituted.csv'), index_col=0)
W.index = [str(i).replace('tfr_lmer_', '').replace('.csv', '') for i in W.index]
k, nf, nt = Hp.shape
ext = [-1.5, 1.5, 1, 40]
aligned = X.shape[0] == len(W)
if not aligned:
    print('WARNING: X has %d rows but W has %d. Panel A left unlabelled.'
          % (X.shape[0], len(W)))

MOT = int(sys.argv[2]) if len(sys.argv) > 2 else (
    int(np.argmax(W.loc['N_Acc_L'].values)) + 1 if 'N_Acc_L' in W.index else 2)

fig = plt.figure(figsize=(17, 11))
gs = fig.add_gridspec(2, 1, height_ratios=[1.15, 1], hspace=0.34)
top = gs[0].subgridspec(1, 1)

sub = top[0, 0].subgridspec(k, 2, hspace=0.6, wspace=0.18)
vmax = max(Hp.max(), Hn.max())
for i in range(k):
    for j, (M, cm, lb) in enumerate([(Hp[i], 'Reds', posL), (Hn[i], 'Blues', negL)]):
        c = fig.add_subplot(sub[i, j])
        c.imshow(M, origin='lower', aspect='auto', cmap=cm, vmin=0, vmax=vmax, extent=ext)
        c.axvline(0, color='k', ls='--', lw=0.9)
        c.set_title('motif %d, %s' % (i + 1, lb), fontsize=7, loc='left')
        c.tick_params(labelsize=6)
        if i == k - 1:
            c.set_xlabel('time from %s (s)' % ev, fontsize=7)
        if j == 0:
            c.set_ylabel('Hz', fontsize=7)
fig.text(0.01, 0.955, 'A   motif time-frequency maps (H), %d motifs, two channels' % k, fontsize=10)

bot = gs[1].subgridspec(1, 3, width_ratios=[1, 1, 1.3], wspace=0.18)
for ax_i, (suffix, ttl) in enumerate(
        [('wta', 'B   motif %d weights, cortical surface' % MOT),
         ('subcortical', 'C   motif %d weights, subcortical' % MOT)]):
    ax = fig.add_subplot(bot[0, ax_i]); ax.axis('off')
    png = os.path.join(D, 'brain_renders',
                       'brain_%s_nmf_motif%d_%s.png' % (C, MOT, suffix))
    if os.path.exists(png):
        ax.imshow(mpimg.imread(png))
        ax.set_title(ttl + '\n(hemispheres pooled to left)', fontsize=9, loc='left')
    else:
        ax.text(0.5, 0.5, 'missing:\n%s' % os.path.basename(png),
                ha='center', va='center', fontsize=8)
        ax.set_title(ttl, fontsize=9, loc='left')

e = fig.add_subplot(bot[0, 2])
wf = os.path.join(OUT, 'window_effect_by_region_%s.csv' % C)
af = os.path.join(OUT, 'coverage_adjusted_%s.csv' % C)
if os.path.exists(wf):
    w = pd.read_csv(wf)
    asc = C != 'high_spinner_low_spinner'
    w = w.sort_values('mean_t', ascending=asc).head(12)[::-1]
    y = np.arange(len(w))
    e.barh(y - 0.2, w.mean_t, height=0.4, color='#444444', label='raw')
    if os.path.exists(af):
        adj = pd.read_csv(af).set_index('region')['adj_t']
        e.barh(y + 0.2, [adj.get(r, np.nan) for r in w.region], height=0.4,
               color='#B4472E', label='coverage-adjusted')
    e.set_yticks(y); e.set_yticklabels(w.region, fontsize=7)
    e.axvline(0, color='k', lw=0.8)
    e.set_xlabel('mean t in the a priori window', fontsize=8)
    e.legend(fontsize=7, frameon=False, loc='lower right')
    e.set_title('D   regional effect, model-free\n%s' % signtxt,
                fontsize=9, loc='left')
    e.spines[['top', 'right']].set_visible(False)

fig.suptitle('%s.   NMF as X \u2248 W \u00d7 H.   Red: %s greater.   Blue: %s greater.'
             % (C, posL, negL), fontsize=11, x=0.01, ha='left')
for x in ('pdf', 'png'):
    fig.savefig('%s/Figure4_%s.%s' % (OUT, C, x), dpi=300, bbox_inches='tight')
print('wrote %s/Figure4_%s.pdf  (motif %d in D and E)' % (OUT, C, MOT))
