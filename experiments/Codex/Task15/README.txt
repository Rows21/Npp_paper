SURVIVAL ANALYSIS WORKFLOW

Requirements: R and its recommended survival package. No other packages,
internet access, downloads, or external data files are required.

Run from a terminal:
  Rscript --vanilla survival_analysis.R

On this Windows machine, from PowerShell:
  & 'C:\Program Files\R\R-4.6.1\bin\Rscript.exe' --vanilla .\survival_analysis.R

An optional first argument changes the output directory:
  Rscript --vanilla survival_analysis.R custom_results

Open results/survival_report.html for the full report. Keep it beside the PNG
files when moving it. All figures also have vector PDF versions.

Outputs include the cleaned five-variable dataset, cleaning audit, dataset
summaries, KM estimates and medians, numbers at risk, log-rank results, Cox
coefficients/HRs/95% CIs/p-values, Schoenfeld tests (including GLOBAL), residuals,
four figures in PNG and PDF formats, validation checks, saved model objects,
plain-text results, and session information.

status is 0=censored and 1=death after cleaning; Female is compared with Male.
Age is numeric per year and ph.ecog is numeric per point. Every analysis uses
the same complete-case cohort. The script checks event coding, sample counts,
log-rank arithmetic, HR/CI arithmetic, KM bounds, and PH test output.
