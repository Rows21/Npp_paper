Survival analysis workflow
==========================

Requirements: R and the recommended R package survival.
No external dataset, internet download, or additional plotting package is needed.

Run from this directory:
  Rscript --vanilla survival_workflow.R

Windows PowerShell, when Rscript is not on PATH:
  & 'C:\Program Files\R\R-4.6.1\bin\Rscript.exe' --vanilla survival_workflow.R

Optional custom output directory:
  Rscript --vanilla survival_workflow.R results_custom

Open results/report.html for the complete report. It embeds all figures and can
be shared as a single file. Figures also have PNG, PDF, and SVG versions.

Main numeric outputs:
  cleaned_lung.csv                  Cleaned five-variable analysis dataset
  preprocessing_audit.csv           Sequential exclusion counts
  cohort_summary.csv                Overall and sex-specific summaries
  ecog_distribution.csv             ECOG score counts by sex
  excluded_records.csv              Excluded observations with source rows
  source_row_map.csv                Cleaned row to original dataset row
  logrank_test.csv                  Two-sided log-rank statistic, df, p-value
  km_estimates.csv                  KM estimates and pointwise 95% CIs
  km_median_survival.csv            Sex-specific median survival and 95% CIs
  km_numbers_at_risk.csv            Counts immediately before plotted times
  cox_results.csv                   Coefficients, HRs, 95% CIs, Wald p-values
  proportional_hazards_tests.csv    Schoenfeld term and global score tests
  scaled_schoenfeld_residuals.csv   Scaled residuals and transformed time
  residuals_and_influence.csv       Martingale/deviance residuals and DFBETAs

Reproducibility outputs:
  analysis_objects.rds              Cleaned data and fitted model objects
  analysis_summary.txt              Detailed R summaries
  session_info.txt                  R and package versions
  validation.txt                    Internal consistency check results

Model: Surv(time, status) ~ age + sex + ph.ecog
  status: 1=death, 0=censored (recoded from original 2/1)
  sex: Male reference, Female comparison
  age: numeric, HR per one year
  ph.ecog: numeric, HR per one point
  Cox ties: Efron; PH time transform: Kaplan-Meier

The output directory is created automatically. Re-running replaces workflow
outputs with the same filenames. The analysis uses complete cases only in the
five selected variables, so missing values elsewhere do not exclude records.
