"""Posterior predictive check on the fitted beta model, using HSSM's own
simulator so the parameterisation cannot be got wrong. Reads the saved idata;
refits nothing, overwrites nothing."""
import os, glob
import numpy as np, pandas as pd, arviz as az, hssm
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt

IDATA = '${WOF_WORK}/wof_revision/derivatives/ddm_beta/hssm_beta_simple_idata.nc'
TRIALS = '${WOF_WORK}/wof_revision/derivatives/ddm_prevwheel/ddm_prevwheel_trials.csv'
OUT = '${WOF_WORK}/wof_revision/derivatives/ddm_ppc'
NSIM = 100
os.makedirs(OUT, exist_ok=True)

d = pd.read_csv(TRIALS)
n = len(d)
pid = d.participant_id.values
hi = d.highly_imbalanced.values

i = az.from_netcdf(IDATA)
post = i.posterior.stack(sample=('chain', 'draw'))
print(f'{n} trials, {post.sizes["sample"]} posterior draws')
print('note: beta_z is set to 0 (its within-participant mean), so this checks')
print('      the RT distribution and overall choice rate, not the beta effect')

rng = np.random.default_rng(0)
draws = rng.choice(post.sizes['sample'], NSIM, replace=False)
qs = [0.1, 0.25, 0.5, 0.75, 0.9]
sim_q, sim_p, keep = [], [], []

for j in draws:
    v = float(post['v_Intercept'][j]) + float(post['v_highly_imbalanced'][j]) * hi
    if 'v_1|participant_id' in post:
        v = v + post['v_1|participant_id'][:, j].values[pid]
    a = np.full(n, float(post['a_Intercept'][j]))
    if 'a_1|participant_id' in post:
        a = a + post['a_1|participant_id'][:, j].values[pid]
    theta = {'v': v, 'a': np.maximum(a, 0.05),
             'z': np.full(n, float(post['z'][j])),
             't': np.full(n, float(post['t'][j]))}
    out = hssm.simulate_data('ddm', theta=theta, size=1, output_df=True)
    rt = out['rt'].values; resp = out['response'].values
    ok = np.isfinite(rt) & (rt > 0)
    if ok.sum() < 0.5 * n:
        continue
    sim_q.append(np.quantile(rt[ok], qs))
    sim_p.append((resp[ok] == 1).mean())
    keep.append(rt[ok])

sim_q = np.array(sim_q); sim_p = np.array(sim_p)
obs_q = np.quantile(d.rt, qs); obs_p = (d.response == 1).mean()
print(f'\n{len(sim_q)} usable simulated datasets')

print('\nRT QUANTILES')
print(f'  {"q":>6s} {"observed":>10s} {"predicted":>10s} {"95% interval":>22s}')
for k, q in enumerate(qs):
    lo, hi_ = np.percentile(sim_q[:, k], [2.5, 97.5])
    flag = '' if lo <= obs_q[k] <= hi_ else '   <-- outside'
    print(f'  {q:6.0%} {obs_q[k]:10.3f} {sim_q[:,k].mean():10.3f} '
          f'  [{lo:.3f}, {hi_:.3f}]{flag}')
lo, hi_ = np.percentile(sim_p, [2.5, 97.5])
print(f'\nRISKY CHOICES  observed {obs_p:.3f}, predicted {sim_p.mean():.3f} '
      f'[{lo:.3f}, {hi_:.3f}]{"" if lo <= obs_p <= hi_ else "   <-- outside"}')

fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
ax[0].hist(d.rt, bins=45, range=(0, 5), density=True, color='#b2182b',
           alpha=0.45, label=f'observed (n = {n})')
pooled = np.concatenate(keep)
ax[0].hist(pooled, bins=45, range=(0, 5), density=True,
           histtype='step', color='#2166ac', lw=2, label='predicted')
ax[0].axvline(float(post['t'].mean()), color='0.3', ls='--',
              label=f"fitted t = {float(post['t'].mean()):.2f} s")
ax[0].set_xlabel('Reaction time (s)'); ax[0].set_ylabel('Density')
ax[0].legend(frameon=False, fontsize=9)
ax[0].set_title('A   Reaction time distribution', loc='left', fontsize=11)
ax[0].spines[['top', 'right']].set_visible(False)

for k, q in enumerate(qs):
    ax[1].scatter(np.full(len(sim_q), q), sim_q[:, k], s=8,
                  color='#9db0c4', alpha=0.5)
    ax[1].scatter([q], [obs_q[k]], s=80, color='#b2182b', zorder=3,
                  label='observed' if k == 0 else None)
ax[1].set_xlabel('Quantile'); ax[1].set_ylabel('Reaction time (s)')
ax[1].legend(frameon=False, fontsize=9)
ax[1].set_title('B   Quantiles, predicted against observed', loc='left', fontsize=11)
ax[1].spines[['top', 'right']].set_visible(False)

fig.tight_layout()
p = os.path.join(OUT, 'ppc_beta_simple.png')
fig.savefig(p, dpi=200); print(f'\nWritten: {p}')
