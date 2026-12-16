# --------------------------------------- B and C  per-condition TFR maps
try:
    _npz = os.path.join(B, 'tfr_cluster_by_outcome', 'subject_maps.npz')
    _D = np.load(_npz)
    _fr, _tmz = _D['freqs'], _D['times']
    _M = {'loss': _D['loss'].mean(axis=0), 'win': _D['win'].mean(axis=0)}
    _zl = max(float(np.nanpercentile(np.abs(_M[k]), 99)) for k in _M)
    print('panels B and C colour limit: +/- %.2f' % _zl)
    for _a, _k, _ttl, _L in ((a_tl, 'loss', 'Losses', 'B'),
                             (a_tw, 'win', 'Wins', 'C')):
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
