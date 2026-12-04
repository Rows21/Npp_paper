LUNG SURVIVAL ANALYSIS

Run from this folder:
  Rscript --vanilla run_survival_analysis.R

On this Windows machine:
  & 'C:\Program Files\R\R-4.6.1\bin\Rscript.exe' --vanilla .\run_survival_analysis.R

Optional custom output folder:
  Rscript --vanilla run_survival_analysis.R path/to/output

Requires R and its recommended package survival. No plotting/report packages,
network dataset downloads, or interactive input are required. If survival is
absent, install it once with install.packages("survival").

Main deliverable:
  results/survival_report.html  -- standalone report with embedded images

Other outputs:
  results/analysis_summary.txt -- numerical results and model summary
  results/data/               -- cleaned analysis cohort
  results/tables/             -- full-precision CSV tables and diagnostics
  results/plots/              -- Kaplan-Meier, forest, Schoenfeld, residual/
                                influence figures, each in PNG and PDF
  results/models/             -- data and fitted model objects in one RDS file
  results/session_info.txt    -- R and package versions
  results/validation.txt      -- integration check results

The script uses the same complete-case cohort for all analyses. It recodes
status to 1=death and 0=censored, uses Male as the sex reference, models age per
year and ECOG per point, uses Efron ties for the Cox model, and applies the
KM time transformation for the Schoenfeld tests. See the report for methods,
diagnostic interpretation, and limitations. Re-running refreshes outputs.
