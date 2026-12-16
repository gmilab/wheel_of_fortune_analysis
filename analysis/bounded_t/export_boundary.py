import arviz as az, numpy as np, pandas as pd
D = '${WOF_WORK}/wof_revision/derivatives/ddm_battery_time'
po = az.from_netcdf(D + '/a_logtime_z_re_idata.nc').posterior
ai = po['a_Intercept'].values.ravel()
al = po['a_log_trial'].values.ravel()
rows = []
for t in range(1, 101):
    a = ai + al * np.log1p(t)
    lo, hi = az.hdi(a, hdi_prob=.95)
    rows.append((t, a.mean(), lo, hi))
pd.DataFrame(rows, columns=['trial', 'a', 'lo', 'hi']).to_csv(
    D + '/boundary_curve.csv', index=False)
print('wrote', D + '/boundary_curve.csv')
