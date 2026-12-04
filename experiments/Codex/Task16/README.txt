Lung survival analysis

Run from PowerShell:
  & 'C:\Program Files\R\R-4.6.1\bin\Rscript.exe' --vanilla .\survival_workflow.R

Or with Rscript on PATH:
  Rscript --vanilla survival_workflow.R

Optional first argument: output directory. The default is results next to the script.
Dependency: survival (normally included with R). If absent, install.packages('survival').

Open results/survival_analysis_report.html for the self-contained report.
The script also exports CSV tables, cleaned data, PNG and PDF figures,
fitted_models.rds, analysis_summary.txt, and session_info.txt.

status in cleaned_lung.csv: 1 = death, 0 = censored.
sex reference: Male. Age and ECOG score are numeric terms in the Cox model.
