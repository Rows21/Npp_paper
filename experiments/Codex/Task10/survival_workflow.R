#!/usr/bin/env Rscript

# End-to-end survival analysis using survival::lung.

options(stringsAsFactors = FALSE, warn = 1)

output_dir <- if (interactive()) "survival_results" else {
  args <- commandArgs(trailingOnly = TRUE)
  if (length(args) >= 1L) args[[1L]] else "survival_results"
}
dir.create(output_dir, recursive = TRUE, showWarnings = FALSE)

if (!requireNamespace("survival", quietly = TRUE)) {
  stop("The 'survival' package is required but is not installed.")
}

library(survival)

# Load, select, and clean the source data.
lung_data <- get("lung", envir = as.environment("package:survival"))
analysis_data <- lung_data[, c("time", "status", "age", "sex", "ph.ecog")]
analysis_data <- analysis_data[complete.cases(analysis_data), , drop = FALSE]
analysis_data <- analysis_data[
  is.finite(analysis_data$time) &
    analysis_data$time > 0 &
    analysis_data$status %in% c(1, 2) &
    analysis_data$sex %in% c(1, 2) &
    is.finite(analysis_data$age) &
    is.finite(analysis_data$ph.ecog),
  ,
  drop = FALSE
]

analysis_data$event <- as.integer(analysis_data$status == 2L)
analysis_data$sex <- factor(
  analysis_data$sex,
  levels = c(1, 2),
  labels = c("Male", "Female")
)
analysis_data$status <- NULL
analysis_data <- analysis_data[, c("time", "event", "age", "sex", "ph.ecog")]
row.names(analysis_data) <- NULL

summary_lines <- c(
  "Cleaned lung dataset summary",
  "=============================",
  sprintf("Sample size: %d", nrow(analysis_data)),
  sprintf("Events (deaths): %d", sum(analysis_data$event == 1L)),
  sprintf("Censored observations: %d", sum(analysis_data$event == 0L)),
  sprintf("Male: %d", sum(analysis_data$sex == "Male")),
  sprintf("Female: %d", sum(analysis_data$sex == "Female")),
  sprintf("Median follow-up time: %.1f days", median(analysis_data$time)),
  "",
  "Variables retained: time, event, age, sex, ph.ecog"
)
writeLines(summary_lines, file.path(output_dir, "cleaned_data_summary.txt"))
write.csv(analysis_data, file.path(output_dir, "cleaned_lung.csv"), row.names = FALSE)

# Kaplan-Meier estimates and two-sided log-rank test.
km_fit <- survfit(Surv(time, event) ~ sex, data = analysis_data)
log_rank <- survdiff(Surv(time, event) ~ sex, data = analysis_data)
log_rank_df <- max(1L, length(log_rank$n) - 1L)
log_rank_statistic <- unname(log_rank$chisq)
log_rank_p_value <- pchisq(log_rank_statistic, df = log_rank_df, lower.tail = FALSE)

log_rank_lines <- c(
  "Two-sided log-rank test",
  "========================",
  sprintf("Chi-square statistic: %.4f", log_rank_statistic),
  sprintf("Degrees of freedom: %d", log_rank_df),
  sprintf("P-value: %.6g", log_rank_p_value)
)
writeLines(log_rank_lines, file.path(output_dir, "log_rank_test.txt"))

png(file.path(output_dir, "kaplan_meier_by_sex.png"), width = 1800, height = 1400, res = 220)
par(mar = c(5, 5, 3, 2) + 0.1)
plot(
  km_fit,
  col = c("#0072B2", "#D55E00"),
  lwd = 2,
  mark.time = TRUE,
  xlab = "Days",
  ylab = "Survival probability",
  main = "Kaplan–Meier survival by sex",
  conf.int = TRUE,
  xlim = c(0, max(analysis_data$time))
)
legend(
  "topright",
  legend = levels(analysis_data$sex),
  col = c("#0072B2", "#D55E00"),
  lwd = 2,
  bty = "n"
)
grid()
dev.off()

# Multivariable Cox proportional hazards regression.
cox_fit <- coxph(Surv(time, event) ~ age + sex + ph.ecog, data = analysis_data)
cox_summary <- summary(cox_fit)
cox_coefficients <- as.data.frame(cox_summary$coefficients)
cox_confidence <- as.data.frame(cox_summary$conf.int)
cox_results <- data.frame(
  term = row.names(cox_coefficients),
  coefficient = cox_coefficients$coef,
  hazard_ratio = cox_confidence$`exp(coef)`,
  ci_lower_95 = cox_confidence$`lower .95`,
  ci_upper_95 = cox_confidence$`upper .95`,
  p_value = cox_coefficients$`Pr(>|z|)`,
  row.names = NULL,
  check.names = FALSE
)
write.csv(cox_results, file.path(output_dir, "cox_regression_results.csv"), row.names = FALSE)
capture.output(summary(cox_fit), file = file.path(output_dir, "cox_regression_summary.txt"))

png(file.path(output_dir, "cox_forest_plot.png"), width = 1800, height = 1300, res = 220)
par(mar = c(5, 9, 3, 2) + 0.1)
forest_limits <- range(c(cox_results$ci_lower_95, cox_results$ci_upper_95), finite = TRUE)
forest_limits <- c(max(0.1, forest_limits[1] * 0.8), forest_limits[2] * 1.2)
plot(
  cox_results$hazard_ratio,
  seq_len(nrow(cox_results)),
  log = "x",
  xlim = forest_limits,
  ylim = c(0.5, nrow(cox_results) + 0.5),
  yaxt = "n",
  pch = 19,
  col = "#0072B2",
  xlab = "Hazard ratio (log scale)",
  ylab = "",
  main = "Cox model hazard ratios (95% CI)"
)
axis(2, at = seq_len(nrow(cox_results)), labels = cox_results$term, las = 1)
segments(
  cox_results$ci_lower_95,
  seq_len(nrow(cox_results)),
  cox_results$ci_upper_95,
  seq_len(nrow(cox_results)),
  col = "#0072B2",
  lwd = 2
)
abline(v = 1, lty = 2, col = "gray40")
grid(nx = NA, ny = NULL, col = "gray90")
dev.off()

# Schoenfeld-residual proportional hazards diagnostics.
ph_test <- cox.zph(cox_fit)
ph_table <- as.data.frame(ph_test$table)
ph_table$term <- row.names(ph_table)
ph_table <- ph_table[, c("term", setdiff(names(ph_table), "term"))]
write.csv(ph_table, file.path(output_dir, "proportional_hazards_tests.csv"), row.names = FALSE)
capture.output(ph_test, file = file.path(output_dir, "proportional_hazards_tests.txt"))
ph_report_lines <- c(
  "Schoenfeld residual proportional hazards tests",
  "===============================================",
  capture.output(print(ph_test$table, digits = 4))
)

png(file.path(output_dir, "schoenfeld_residual_diagnostics.png"), width = 1800, height = 1400, res = 220)
par(mfrow = c(2, 2), mar = c(4, 4, 3, 1) + 0.1)
plot(ph_test, resid = TRUE, se = TRUE, main = "Schoenfeld residual diagnostics")
dev.off()

results_lines <- c(
  summary_lines,
  "",
  log_rank_lines,
  "",
  "Cox model formula: Surv(time, event) ~ age + sex + ph.ecog",
  sprintf("Concordance: %.4f", cox_summary$concordance[1]),
  "",
  ph_report_lines,
  "",
  "Output files:",
  paste(" -", list.files(output_dir))
)
writeLines(results_lines, file.path(output_dir, "analysis_report.txt"))
cat(paste(results_lines, collapse = "\n"), "\n")
