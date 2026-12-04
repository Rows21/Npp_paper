LUNG SURVIVAL ANALYSIS WORKFLOW

Run from this directory:
  Rscript --vanilla survival_workflow.R

On this Windows installation (PowerShell):
  & 'C:\Program Files\R\R-4.6.1\bin\Rscript.exe' --vanilla survival_workflow.R

Optional: pass an output directory as the first argument.
  Rscript --vanilla survival_workflow.R my_results

Requires R and the survival package (normally included with R).
The workflow loads survival::lung locally; no download is required.

Open results/survival_report.html for the complete report with embedded figures.
Read results/analysis_summary.txt for a plain-text statistical summary.

Outputs in results/:
  cleaned_lung.csv                   Five cleaned/re-coded analysis variables
  source_row_map.csv                 Original dataset row for each cleaned row
  cleaning_flow.csv                  Sequential exclusion counts
  missingness.csv                    Missing counts in requested variables
  sample_summary.csv                 Overall and sex-specific descriptive summaries
  ecog_counts.csv                    ECOG score counts by sex
  km_summary.csv                     KM median survival and confidence limits
  km_curve_estimates.csv             KM step estimates, risks, events, censoring, CIs
  km_at_selected_times.csv           KM estimates at 0, 180, 365, 730 days
  logrank_test.csv                   Two-sided log-rank chi-square, df, p-value
  cox_regression.csv                 Coefficients, SEs, HRs, 95% CIs, Wald p-values
  proportional_hazards_tests.csv     Individual and global Schoenfeld score tests
  scaled_schoenfeld_residuals.csv    Event times, transformed times, scaled residuals
  residuals_and_influence.csv        Partial/martingale/deviance residuals, DFBETAS
  analysis_objects.rds               Data and fitted survival/Cox/PH objects
  session_info.txt                  R/package/platform details
  analysis_summary.txt              Complete numerical summary
  survival_report.html              Standalone report, including embedded figures

Four figures are exported in both PNG and PDF format:
  kaplan_meier_by_sex
  cox_forest_plot
  schoenfeld_diagnostics
  residual_and_influence_diagnostics

Analysis choices:
  - Same complete-case sample for every analysis.
  - status is recoded 0=censored, 1=death; sex reference is Male.
  - Age (per year) and ECOG (per point) enter the Cox model numerically.
  - Cox model uses Efron ties and Wald confidence intervals/p-values.
  - PH diagnostics use cox.zph with the KM transformation and global test.
  - Log-rank test is unadjusted; Cox estimates adjust for all three predictors.
  - Diagnostics do not trigger automatic exclusions or changes to the model.
