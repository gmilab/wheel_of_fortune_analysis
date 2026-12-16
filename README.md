# Wheel of Fortune, analysis code

Analysis code for the study of ventral striatal encoding of risk and foregone
reward in adolescents undergoing intracranial monitoring.

The task software is in a separate repository:
https://github.com/gmilab/wheel_of_fortune

## Data

The recordings are clinical intracranial EEG from paediatric patients and are
not public. They are available on reasonable request, subject to research
ethics board approval. This repository contains code only.

## Setup

Paths appear as three placeholders that you set for your own installation:

- `${WOF_SOURCE}` the tree holding the preprocessed recordings
- `${WOF_WORK}` the working tree where derivatives are written
- `${WOF_PYTHON}` the interpreter, where a script names one

Participants are published as P01 to P20. To run against the original
recordings, copy `config_local_template.py` to `config_local.py` and fill in
the identifier each code corresponds to in your own data tree. That file stays
on your own system: `.gitignore` excludes it, so it never becomes part of this
repository.

Dependencies are in `requirements.txt`. Mixed-effects models use pymer4, which
needs a working R installation with lme4.

## Layout

- `figures/` scripts that draw the main and supplementary figures
- `figures/all_contacts/` the regional and matrix-factorization pipeline behind Figure 4
- `analysis/` upstream analyses producing the derivatives the figures read
- `responses/` analyses reported in the response to reviewers but not in the paper

## Code map

### Figure 1, task, behaviour, recording sites, sample

| Panel | Script |
|---|---|
| B wheel types | [`figures/fig1_assemble.py`](figures/fig1_assemble.py) |
| C proportion selected, win rate | [`figures/fig1_panels_cg.py`](figures/fig1_panels_cg.py) |
| E reaction time and risk preference | [`figures/fig1E_with_boundary.py`](figures/fig1E_with_boundary.py) |
| E decision boundary | [`analysis/bounded_t/ddm_battery_time.py`](analysis/bounded_t/ddm_battery_time.py), then [`export_boundary.py`](analysis/bounded_t/export_boundary.py) |
| F reaction time by previous wheel | [`figures/fig1F_prev_wheel_rt.py`](figures/fig1F_prev_wheel_rt.py) |
| G fitted diffusion process | [`figures/fig_ddm_schematic.py`](figures/fig_ddm_schematic.py) |
| H demographics | [`figures/table_s1_counts.py`](figures/table_s1_counts.py) |

Panels A and D were prepared outside this repository.

### Figure 2, low-frequency activity and foregone reward

Assembled by `figures/fig2_assemble_v6.py`.

| Panel | Script |
|---|---|
| A evoked response | [`figures/erp_pooled_valence.py`](figures/erp_pooled_valence.py) |
| B, C time-frequency by outcome | [`figures/tfr_cluster_by_outcome.py`](figures/tfr_cluster_by_outcome.py) |
| D envelope, five conditions | [`figures/slow_outcome_envelope.py`](figures/slow_outcome_envelope.py) |
| E windowed means | [`figures/r2_2_windowed.py`](figures/r2_2_windowed.py), [`figures/beta_window_contrasts.py`](figures/beta_window_contrasts.py) |
| F, G full-plane contrasts | [`figures/fig3a_clusters.py`](figures/fig3a_clusters.py), [`figures/tfce_windows_v2.py`](figures/tfce_windows_v2.py) |
| H envelope against amount missed | [`figures/r2_3_parametric_v3.py`](figures/r2_3_parametric_v3.py) |
| I 15 against 100 points | [`figures/foregone_within_choice.py`](figures/foregone_within_choice.py) |

### Figure 3, beta dynamics and risky selection

Assembled by `figures/fig3_assemble_v2.py`, panels B and D by `figures/fig3_panels_bd.py`.

| Panel | Script |
|---|---|
| A choice-locked map | [`figures/fig3a_panel.py`](figures/fig3a_panel.py), corrected by [`figures/tfce_fig3a.py`](figures/tfce_fig3a.py) |
| C windowed beta | [`figures/beta_window_contrasts.py`](figures/beta_window_contrasts.py) |
| D beta against chosen minus unchosen | [`figures/fig_risk_scaling_linear.py`](figures/fig_risk_scaling_linear.py) |
| E drift posterior | [`figures/ddm_hssm_beta_simple.py`](figures/ddm_hssm_beta_simple.py), drawn by [`figures/plot_hssm_beta.py`](figures/plot_hssm_beta.py) |
| F drift across beta range | [`figures/ddm_hssm_beta.py`](figures/ddm_hssm_beta.py) |
| G effect on each parameter | [`figures/ddm_hssm_beta_onbound.py`](figures/ddm_hssm_beta_onbound.py), [`figures/ddm_hssm_beta_onstart.py`](figures/ddm_hssm_beta_onstart.py), [`figures/ddm_hssm_beta_inter.py`](figures/ddm_hssm_beta_inter.py) |
| H area under the curve by quintile | [`figures/auc_by_quintile.py`](figures/auc_by_quintile.py) |

### Figure 4, distributed cortico-subcortical networks

Pipeline order in `figures/all_contacts/`:

1. [`wof_parse_tfrs_19.py`](figures/all_contacts/wof_parse_tfrs_19.py) per-subject regional time-frequency representations
2. [`wof_region_specific_lmers_19.py`](figures/all_contacts/wof_region_specific_lmers_19.py), [`region_lmers_lowmem.py`](figures/all_contacts/region_lmers_lowmem.py) regional t-maps
3. [`nmf_allregions.py`](figures/all_contacts/nmf_allregions.py) the factorization
4. [`coverage_adjusted_rank.py`](figures/all_contacts/coverage_adjusted_rank.py) coverage-adjusted regional effects
5. [`window_frac_fdr.py`](figures/all_contacts/window_frac_fdr.py) window-restricted regional effects

| Panel | Script |
|---|---|
| A contact coverage | [`fig_coverage.py`](figures/all_contacts/fig_coverage.py) |
| C, D factorization schematic | [`fig4_xwh.py`](figures/all_contacts/fig4_xwh.py) |
| E, F motif rows | [`fig_row_v2.py`](figures/all_contacts/fig_row_v2.py), bars by [`fig_bars.py`](figures/all_contacts/fig_bars.py) |
| E, F brain renders | [`fig_brain_renders.py`](figures/all_contacts/fig_brain_renders.py), [`fig_brain_subcortical.py`](figures/all_contacts/fig_brain_subcortical.py) |

Motif stability: [`loso_summary.py`](figures/all_contacts/loso_summary.py) participant exclusion,
`stability_seeds_bootstrap.py` random initialization and regional resampling.

### Supplementary figures

| Figure | Script |
|---|---|
| S1 evoked responses | [`figures/wof_erp_alignment_v4.py`](figures/wof_erp_alignment_v4.py) |
| S2 pre-outcome referenced maps | [`figures/fig_s12_tfce_base_twosided.py`](figures/fig_s12_tfce_base_twosided.py), maps from [`figures/tfr_cluster_by_outcome_base.py`](figures/tfr_cluster_by_outcome_base.py) |
| S3 low-frequency by outcome | [`figures/fig_s1_rebuild.py`](figures/fig_s1_rebuild.py) |
| S4 prediction-error quantities | [`figures/plot_r2_3_tcourses.py`](figures/plot_r2_3_tcourses.py) |
| S5 post-outcome beta | [`figures/beta_outcome_envelope.py`](figures/beta_outcome_envelope.py), [`figures/tfce_post_outcome.py`](figures/tfce_post_outcome.py) |
| S6 decision time | [`figures/figS_rt_beta_v2.py`](figures/figS_rt_beta_v2.py), [`figures/figS_rt_lowfreq.py`](figures/figS_rt_lowfreq.py), merged by [`figures/merge_s6_s13_stacked.py`](figures/merge_s6_s13_stacked.py) |
| S7 dimensionality and components | [`figures/all_contacts/fig_s2_full.py`](figures/all_contacts/fig_s2_full.py) |
| S9 additional motifs | [`figures/all_contacts/fig_s4_motifs.py`](figures/all_contacts/fig_s4_motifs.py) |
| S10 leave-one-participant-out window | [`figures/figS9_loso_window.py`](figures/figS9_loso_window.py) |

Supplementary Figure S8 was prepared outside this repository.

### Supplementary tables

| Table | Script |
|---|---|
| S1 demographics | [`figures/table_s1_counts.py`](figures/table_s1_counts.py) |
| S3 choice-locked search spaces | [`figures/make_table_s4.py`](figures/make_table_s4.py) |
| S4 electrode coverage by region | [`figures/all_contacts/make_tableS1.py`](figures/all_contacts/make_tableS1.py) |
| S5 regional window-restricted effects | [`figures/all_contacts/make_table_window.py`](figures/all_contacts/make_table_window.py) |
| S6 outcome-locked search spaces | [`figures/make_table_s6.py`](figures/make_table_s6.py) |

Some script names carry numbering from an earlier draft of the supplement. The
table above gives the published numbers.
