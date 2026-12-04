SURVIVAL ANALYSIS WORKFLOW

Run from this directory:
  Rscript --vanilla survival_workflow.R

If Rscript is not on PATH, in Windows PowerShell use:
  $env:LC_ALL = 'C'
  & 'C:\Program Files\R\R-4.6.1\bin\Rscript.exe' --vanilla .\survival_workflow.R

The optional LC_ALL setting avoids host locale startup warnings.
Requirements: R and its recommended survival package. If survival is missing,
install it in R with install.packages('survival').

The script automatically loads survival::lung. No external data is required.
Optional output directory:
  Rscript --vanilla survival_workflow.R path/to/output

Open results/survival_report.html in a browser after running the workflow.
Keep the results directory together: the HTML links to local images, vector
PDFs, numerical CSVs, model objects, text output, and session information.

Main outputs:
  survival_report.html                Integrated methods, results, and diagnostics
  analysis_summary.txt                Full model/test output and data summary
  cleaned_lung.csv                    Five requested variables; binary status
  preprocessing_flow.csv              Counts retained and excluded
  excluded_observations.csv           Original row indices and exclusion reasons
  cox_regression.csv                  Coefficients, HRs, 95% CIs, and Wald p-values
  logrank_test.csv                    Two-sided log-rank statistic, df, and p-value
  proportional_hazards_tests.csv      Term-specific and global PH score tests
  fitted_models.rds                  KM, log-rank, Cox, and PH-test R objects
  session_info.txt                    R/package versions and environment

All four figure sets are available as PNG and PDF:
  kaplan_meier_by_sex
  cox_forest
  schoenfeld_diagnostics
  residual_influence_diagnostics

Male is the sex reference. Age is per year and ECOG is numeric per point.
The script uses complete cases on the five specified variables for all analyses.
Rerunning replaces generated files with the same names in the output directory.
No raw dataset or installed package files are modified.
