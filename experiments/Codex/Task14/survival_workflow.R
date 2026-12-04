#!/usr/bin/env Rscript

options(stringsAsFactors = FALSE)

required_packages <- "survival"
missing_packages <- required_packages[
  !vapply(required_packages, requireNamespace, logical(1), quietly = TRUE)
]
if (length(missing_packages) > 0L) {
  stop(
    "Required R package(s) are not installed: ",
    paste(missing_packages, collapse = ", "),
    call. = FALSE
  )
}

suppressPackageStartupMessages(library(survival))

output_dir <- file.path(getwd(), "survival_results")
if (!dir.exists(output_dir)) {
  dir.create(output_dir, recursive = TRUE)
}

# Load and clean the data. In survival::lung, status 1 is censored and 2 is
# dead; sex 1 is male and 2 is female.
analysis_data <- survival::lung[, c("time", "status", "age", "sex", "ph.ecog")]
analysis_data <- analysis_data[
  complete.cases(analysis_data) &
    analysis_data$time > 0 &
    analysis_data$status %in% c(1, 2) &
    analysis_data$sex %in% c(1, 2),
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
  "Survival analysis workflow",
  paste0("Generated: ", format(Sys.time(), "%Y-%m-%d %H:%M:%S %Z")),
  "",
  "Cleaned dataset summary",
  paste0("Sample size: ", nrow(analysis_data)),
  paste0("Events (death): ", sum(analysis_data$event == 1L)),
  paste0("Censored: ", sum(analysis_data$event == 0L)),
  paste0("Male: ", sum(analysis_data$sex == "Male")),
  paste0("Female: ", sum(analysis_data$sex == "Female")),
  paste0("Missing values remaining: ", sum(is.na(analysis_data)))
)
write.csv(analysis_data, file.path(output_dir, "cleaned_lung_data.csv"), row.names = FALSE)
writeLines(summary_lines, file.path(output_dir, "dataset_summary.txt"))

surv_object <- Surv(time = analysis_data$time, event = analysis_data$event)
km_fit <- survfit(surv_object ~ sex, data = analysis_data)
logrank_test <- survdiff(surv_object ~ sex, data = analysis_data, rho = 0)
logrank_statistic <- unname(logrank_test$chisq)
logrank_p_value <- pchisq(
  logrank_statistic,
  df = length(logrank_test$n) - 1L,
  lower.tail = FALSE
)

png(
  filename = file.path(output_dir, "kaplan_meier_by_sex.png"),
  width = 1800,
  height = 1400,
  res = 180
)
plot(
  km_fit,
  col = c("#1B9E77", "#D95F02"),
  lwd = 2,
  mark.time = TRUE,
  xlab = "Time (days)",
  ylab = "Survival probability",
  main = "Kaplan–Meier survival by sex",
  xaxs = "i",
  yaxs = "i"
)
legend(
  "topright",
  legend = levels(analysis_data$sex),
  col = c("#1B9E77", "#D95F02"),
  lwd = 2,
  bty = "n"
)
grid()
dev.off()

cox_fit <- coxph(surv_object ~ age + sex + ph.ecog, data = analysis_data)
cox_coefficients <- summary(cox_fit)$coefficients
cox_confidence_intervals <- summary(cox_fit)$conf.int
cox_results <- data.frame(
  term = row.names(cox_coefficients),
  coefficient = cox_coefficients[, "coef"],
  hazard_ratio = cox_confidence_intervals[, "exp(coef)"],
  conf_low_95 = cox_confidence_intervals[, "lower .95"],
  conf_high_95 = cox_confidence_intervals[, "upper .95"],
  p_value = cox_coefficients[, "Pr(>|z|)"],
  row.names = NULL,
  check.names = FALSE
)
write.csv(cox_results, file.path(output_dir, "cox_regression_results.csv"), row.names = FALSE)

forest_limits <- range(c(0.5, cox_results$conf_low_95, cox_results$conf_high_95, 2))
png(
  filename = file.path(output_dir, "cox_forest_plot.png"),
  width = 1800,
  height = 1400,
  res = 180
)
par(mar = c(5, 11, 4, 2))
plot(
  cox_results$hazard_ratio,
  seq_len(nrow(cox_results)),
  xlim = forest_limits,
  ylim = c(0.5, nrow(cox_results) + 0.5),
  log = "x",
  pch = 18,
  cex = 1.4,
  yaxt = "n",
  xlab = "Hazard ratio (log scale)",
  ylab = "",
  main = "Cox proportional hazards model"
)
segments(
  cox_results$conf_low_95,
  seq_len(nrow(cox_results)),
  cox_results$conf_high_95,
  seq_len(nrow(cox_results)),
  lwd = 2
)
abline(v = 1, lty = 2, col = "gray40")
axis(2, at = seq_len(nrow(cox_results)), labels = cox_results$term, las = 1)
grid(nx = NA, ny = NULL, col = "gray90")
dev.off()

ph_test <- cox.zph(cox_fit)
ph_table <- as.data.frame(ph_test$table)
ph_table$term <- row.names(ph_table)
ph_table <- ph_table[, c("term", setdiff(names(ph_table), "term"))]
write.csv(ph_table, file.path(output_dir, "proportional_hazards_tests.csv"), row.names = FALSE)

png(
  filename = file.path(output_dir, "proportional_hazards_diagnostics.png"),
  width = 2000,
  height = 1600,
  res = 180
)
par(mfrow = c(2, 2))
plot(ph_test)
dev.off()

model_summary <- capture.output({
  cat("Cox proportional hazards model\n\n")
  print(summary(cox_fit))
  cat("\nSchoenfeld residual proportional hazards tests\n\n")
  print(ph_test$table)
})
writeLines(model_summary, file.path(output_dir, "model_diagnostics.txt"))

results_lines <- c(
  summary_lines,
  "",
  "Kaplan–Meier and log-rank comparison",
  paste0("Log-rank chi-square: ", formatC(logrank_statistic, format = "f", digits = 4)),
  paste0("Log-rank degrees of freedom: ", length(logrank_test$n) - 1L),
  paste0("Log-rank p-value: ", format.pval(logrank_p_value, digits = 4, eps = 1e-15)),
  "",
  "Cox model formula: Surv(time, event) ~ age + sex + ph.ecog",
  "Proportional hazards results are in proportional_hazards_tests.csv.",
  "The global proportional hazards test is the row labeled GLOBAL."
)
writeLines(results_lines, file.path(output_dir, "analysis_results.txt"))

cat(paste(results_lines, collapse = "\n"), "\n\n", sep = "")
cat("Outputs written to: ", normalizePath(output_dir, winslash = "\\", mustWork = TRUE), "\n", sep = "")
