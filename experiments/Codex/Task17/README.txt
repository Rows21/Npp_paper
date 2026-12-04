SURVIVAL ANALYSIS WORKFLOW

Start with results/analysis_report.html for tables, figures, methods, and interpretation.
Keep this HTML file beside its PNG figures. A plain-text report and a four-page
vector PDF of the figures are also included in results/.

RUN
  Rscript --vanilla survival_workflow.R
  Rscript --vanilla survival_workflow.R alternate_results

On this Windows machine:
  & 'C:\Program Files\R\R-4.6.1\bin\Rscript.exe' --vanilla survival_workflow.R

Requires R and survival; splines is included with R. If survival is missing, run
install.packages('survival') once in R. The script loads lung directly from the
installed survival package; no dataset download or manual preprocessing is needed.
R distributes this dataset through data('cancer', package='survival'), which loads lung.

The output directory defaults to results under the current working directory.
Rerunning replaces generated files with the same names within that directory.

CONTENTS
  survival_workflow.R                  Complete executable source
  results/analysis_report.html         Formatted report linked to figures
  results/analysis_report.txt          Numerical results and interpretation
  results/cleaned_lung.csv             Five variables; status 1=death, 0=censored
  results/data_cleaning.csv            Sequential exclusions and retained count
  results/sample_summary.csv           Overall and sex-specific sample summaries
  results/ecog_distribution.csv        ECOG counts by sex
  results/km_medians.csv               Median survival and 95% intervals in days
  results/km_estimates.csv             KM steps, intervals, events, censoring
  results/numbers_at_risk.csv           Counts shown below the KM plot
  results/logrank_test.csv             Two-sided log-rank chi-square, df, p-value
  results/cox_results.csv              Coefficients, HRs, intervals, Wald tests
  results/model_summary.csv            Cox model fit summary and concordance
  results/proportional_hazards_tests.csv  Term and global Schoenfeld score tests
  results/scaled_schoenfeld_residuals.csv  Event-level residuals and time scales
  results/observation_diagnostics.csv  Residuals, DFBETAS, original row identifiers
  results/functional_form_checks.csv   Exploratory likelihood-ratio checks
  results/*.png                       KM, forest, Schoenfeld, residual figures
  results/survival_analysis_plots.pdf  All four figures as vector PDF pages
  results/analysis_objects.rds         Data, fitted models, and diagnostic objects
  results/session_info.txt             R/package versions and session details

MODEL SPECIFICATION
  Surv(time, status) ~ age + sex + ph.ecog
  Male reference; age per year; ECOG treated as numeric per score point.
  Efron ties; 95% Wald HR intervals; log-log KM confidence intervals.
  cox.zph uses the KM transformation of time and includes the global test.
  Extra exploratory checks assess age nonlinearity and ECOG's ordinal specification.
  Influence flags are for inspection; they do not trigger observation removal.

EXECUTED ENVIRONMENT
  R 4.6.1, survival 3.8-6. See results/session_info.txt for full details.
