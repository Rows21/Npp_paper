SURVIVAL ANALYSIS WORKFLOW

Run from this folder:
  Rscript --vanilla survival_workflow.R

On this Windows machine:
  & 'C:\Program Files\R\R-4.6.1\bin\Rscript.exe' --vanilla .\survival_workflow.R

Optional output directory:
  Rscript --vanilla survival_workflow.R path/to/output

Requires R and its recommended survival package. No external data download or
additional plotting/reporting packages are needed. The source is survival::lung.

Start with results/survival_report.html, a self-contained report with embedded
figures. The report includes methods, numerical results, and interpretation.

Other outputs:
  results/analysis_summary.txt  Full statistical output
  results/tables/*.csv         Cleaned data, audit, summaries, tests, residuals
  results/figures/*.png        High-resolution plots
  results/figures/*.pdf        Vector plots
  results/models/*.rds         Data and fitted analysis objects
  results/session_info.txt     R and package versions

Verify numerical identities and exported results from this folder:
  Rscript --vanilla verify_results.R

All analyses use the same complete-case cohort. The cleaned status variable is
0 = censored, 1 = death. Male is the sex reference. Age is modeled per year and
ECOG per point as linear covariates. Cox ties use Efron's method. The workflow
checks proportional hazards with cox.zph (KM transform), and includes additional
residual, influence, and exploratory functional-form diagnostics.

Rerunning replaces generated files in the chosen output directory.
