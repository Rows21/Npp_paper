#!/usr/bin/env Rscript
# End-to-end analysis of survival::lung. Only base R and survival are needed.
# Usage: Rscript --vanilla survival_workflow.R [output_directory]

if (!requireNamespace("survival", quietly = TRUE)) {
  stop("Install the required package first: install.packages('survival')")
}
suppressPackageStartupMessages(library(survival))
args <- commandArgs(trailingOnly = TRUE)
script_arg <- grep("^--file=", commandArgs(), value = TRUE)
project_dir <- if (length(script_arg)) {
  dirname(normalizePath(sub("^--file=", "", script_arg[1]), mustWork = TRUE))
} else getwd()
output_dir <- if (length(args)) args[1] else file.path(project_dir, "results")
dir.create(output_dir, recursive = TRUE, showWarnings = FALSE)
output_dir <- normalizePath(output_dir, mustWork = TRUE)
out <- function(name) file.path(output_dir, name)
save_csv <- function(x, name) write.csv(x, out(name), row.names = FALSE, na = "")
fmt <- function(x, digits = 3) formatC(x, format = "f", digits = digits)
p_fmt <- function(x) trimws(format.pval(x, digits = 4, eps = 0.0001))

# 1. Load and preprocess, retaining only the five requested variables.
raw <- survival::lung
variables <- c("time", "status", "age", "sex", "ph.ecog")
selected <- raw[, variables, drop = FALSE]
complete <- selected[complete.cases(selected), , drop = FALSE]
positive <- complete[is.finite(complete$time) & complete$time > 0, , drop = FALSE]
valid_status <- positive[positive$status %in% c(1, 2), , drop = FALSE]
clean <- valid_status[valid_status$sex %in% c(1, 2), , drop = FALSE]
clean$status <- as.integer(clean$status == 2) # source: 1=censored, 2=death
clean$sex <- factor(clean$sex, levels = c(1, 2), labels = c("Male", "Female"))
contrasts(clean$sex) <- contr.treatment(levels(clean$sex), base = 1)
rownames(clean) <- NULL
stopifnot(nrow(clean) > 0, !anyNA(clean), all(clean$time > 0),
          all(clean$status %in% c(0L, 1L)), nlevels(droplevels(clean$sex)) == 2,
          all(is.finite(clean$age)), all(is.finite(clean$ph.ecog)))
flow <- data.frame(
  step = c("Loaded", "Complete cases in selected variables", "Positive finite time",
           "Valid source status (1 or 2)", "Valid sex (1 or 2); final dataset"),
  retained = c(nrow(raw), nrow(complete), nrow(positive), nrow(valid_status), nrow(clean))
)
flow$excluded_at_step <- c(0L, -diff(flow$retained))
summarize_group <- function(d, label) {
  data.frame(group = label, sample_size = nrow(d), events = sum(d$status),
             censored = sum(d$status == 0), age_mean = mean(d$age),
             age_sd = sd(d$age), age_median = median(d$age),
             age_min = min(d$age), age_max = max(d$age),
             followup_median_days = median(d$time),
             followup_min_days = min(d$time), followup_max_days = max(d$time))
}
dataset_summary <- do.call(rbind, c(list(summarize_group(clean, "Overall")),
  lapply(levels(clean$sex), function(s) summarize_group(clean[clean$sex == s, ], s))))
ecog_counts <- as.data.frame(table(sex = clean$sex, ph.ecog = clean$ph.ecog),
                            responseName = "n")
save_csv(clean, "cleaned_lung.csv")
save_csv(flow, "preprocessing_flow.csv")
save_csv(dataset_summary, "dataset_summary.csv")
save_csv(ecog_counts, "ecog_counts.csv")

# 2. Kaplan-Meier estimation and the standard two-sided log-rank comparison.
km <- survfit(Surv(time, status) ~ sex, data = clean, conf.type = "log-log")
logrank <- survdiff(Surv(time, status) ~ sex, data = clean, rho = 0)
logrank_df <- length(logrank$n) - 1L
logrank_p <- pchisq(logrank$chisq, df = logrank_df, lower.tail = FALSE)
logrank_table <- data.frame(test = "Two-sided log-rank", chisq = logrank$chisq,
                           df = logrank_df, p_value = logrank_p)
logrank_groups <- data.frame(group = sub("^sex=", "", names(logrank$n)),
                            n = as.integer(logrank$n), observed = as.numeric(logrank$obs),
                            expected = as.numeric(logrank$exp))
km_table <- as.data.frame(summary(km)$table)
km_medians <- data.frame(group = sub("^sex=", "", rownames(km_table)),
                        median_days = km_table$median,
                        lower_95 = km_table[["0.95LCL"]],
                        upper_95 = km_table[["0.95UCL"]])
km_summary <- summary(km, censored = TRUE)
km_curve <- data.frame(group = sub("^sex=", "", as.character(km_summary$strata)),
                       time_days = km_summary$time, n_risk = km_summary$n.risk,
                       n_event = km_summary$n.event, n_censor = km_summary$n.censor,
                       survival = km_summary$surv, lower_95 = km_summary$lower,
                       upper_95 = km_summary$upper)
risk_times <- seq(0, floor(max(clean$time) / 200) * 200, by = 200)
risk_summary <- summary(km, times = risk_times, extend = TRUE)
risk_table <- data.frame(group = sub("^sex=", "", as.character(risk_summary$strata)),
                         time_days = risk_summary$time, n_risk = risk_summary$n.risk)
save_csv(logrank_table, "logrank_test.csv")
save_csv(logrank_groups, "logrank_by_sex.csv")
save_csv(km_medians, "km_median_survival.csv")
save_csv(km_curve, "km_survival_estimates.csv")
save_csv(risk_table, "km_numbers_at_risk.csv")

# 3. Adjusted Cox model: age and ECOG enter linearly on the log-hazard scale.
cox <- coxph(Surv(time, status) ~ age + sex + ph.ecog, data = clean,
             ties = "efron", x = TRUE, y = TRUE, model = TRUE, na.action = na.fail)
cox_summary <- summary(cox, conf.int = 0.95)
coef_table <- cox_summary$coefficients
ci_table <- cox_summary$conf.int
labels <- c(age = "Age (per year)", sexFemale = "Female vs Male",
            ph.ecog = "ECOG score (per point)")
cox_results <- data.frame(term = rownames(coef_table),
  comparison = unname(labels[rownames(coef_table)]),
  coefficient = coef_table[, "coef"], standard_error = coef_table[, "se(coef)"],
  hazard_ratio = ci_table[, "exp(coef)"], lower_95 = ci_table[, "lower .95"],
  upper_95 = ci_table[, "upper .95"], z = coef_table[, "z"],
  p_value = coef_table[, "Pr(>|z|)"], row.names = NULL)
model_tests <- do.call(rbind, lapply(c("logtest", "waldtest", "sctest"), function(nm) {
  test <- cox_summary[[nm]]
  data.frame(test = switch(nm, logtest = "Likelihood ratio", waldtest = "Wald",
                           sctest = "Score (log-rank)"),
             chisq = unname(test["test"]), df = unname(test["df"]),
             p_value = unname(test["pvalue"]))
}))
save_csv(cox_results, "cox_regression.csv")
save_csv(model_tests, "cox_model_tests.csv")

# 4. Proportional hazards tests and complementary residual diagnostics.
ph <- cox.zph(cox, transform = "km", terms = TRUE, global = TRUE)
ph_tests <- data.frame(term = rownames(ph$table), chisq = ph$table[, "chisq"],
                       df = ph$table[, "df"], p_value = ph$table[, "p"],
                       row.names = NULL)
martingale <- residuals(cox, type = "martingale")
deviance <- residuals(cox, type = "deviance")
partial <- residuals(cox, type = "partial")
dfbetas <- as.matrix(residuals(cox, type = "dfbetas"))
colnames(dfbetas) <- names(coef(cox))
residual_data <- data.frame(observation = seq_len(nrow(clean)), clean,
  linear_predictor = cox$linear.predictors, martingale = martingale,
  deviance = deviance, partial_age = partial[, "age"],
  partial_ecog = partial[, "ph.ecog"], dfbetas, check.names = FALSE)
names(residual_data)[(ncol(residual_data) - ncol(dfbetas) + 1):ncol(residual_data)] <-
  paste0("dfbetas_", colnames(dfbetas))
save_csv(ph_tests, "proportional_hazards_tests.csv")
save_csv(data.frame(event_time_days = ph$time, transformed_time = ph$x, ph$y),
         "scaled_schoenfeld_residuals.csv")
save_csv(residual_data, "model_residuals.csv")

# All figures are exported as high-resolution PNGs and vector PDFs.
colors <- c("#2369A0", "#C24B35")
figure <- function(stem, plot_function, width = 9, height = 7) {
  for (extension in c("png", "pdf")) {
    if (extension == "png") {
      png(out(paste0(stem, ".png")), width = width, height = height,
          units = "in", res = 160, bg = "white")
    } else {
      pdf(out(paste0(stem, ".pdf")), width = width, height = height,
          useDingbats = FALSE)
    }
    tryCatch(plot_function(), finally = dev.off())
  }
}
figure("kaplan_meier_by_sex", function() {
  layout(matrix(c(1, 2), ncol = 1), heights = c(4.8, 1.7))
  par(mar = c(3.8, 4.5, 3.6, 1.5))
  plot(km, col = colors, lwd = 2, lty = 1, conf.int = TRUE,
       mark.time = TRUE, xlab = "Time (days)", ylab = "Survival probability",
       xlim = c(0, max(clean$time)), ylim = c(0, 1),
       main = "Kaplan-Meier survival by sex")
  legend("topright", legend = levels(clean$sex), col = colors, lwd = 2, bty = "n")
  mtext(paste0("Log-rank: chi-square = ", fmt(logrank$chisq), ", df = ", logrank_df,
               ", p = ", p_fmt(logrank_p)), side = 3, line = 0.4, cex = 0.85)
  par(mar = c(4, 4.5, 0.4, 1.5))
  plot.new()
  plot.window(xlim = c(0, max(clean$time)), ylim = c(0.5, 3), xaxs = "r")
  text(0, 2.8, "Number at risk", adj = 0, font = 2, cex = 0.9)
  for (i in seq_along(levels(clean$sex))) {
    s <- levels(clean$sex)[i]
    rows <- risk_table[risk_table$group == s, ]
    text(rows$time_days, 3 - i, labels = rows$n_risk, col = colors[i], cex = 0.9)
    mtext(s, side = 2, at = 3 - i, las = 1, line = 0.3, col = colors[i], cex = 0.8)
  }
  axis(1, at = risk_times)
  mtext("Dashed curves: pointwise 95% CIs; ticks on curves: censored observations",
        side = 1, line = 3, cex = 0.7)
}, height = 8)
figure("cox_forest_plot", function() {
  par(mar = c(6.5, 11, 4, 2))
  y <- rev(seq_len(nrow(cox_results)))
  plot(cox_results$hazard_ratio, y, log = "x", pch = 19, cex = 1.2,
       xlim = range(c(cox_results$lower_95, cox_results$upper_95)) * c(0.8, 1.3),
       ylim = c(0.6, max(y) + 0.7), yaxt = "n", col = colors[1],
       xlab = "Adjusted hazard ratio (log scale)", ylab = "",
       main = "Multivariable Cox proportional hazards model")
  abline(v = 1, lty = 2, col = "grey50")
  segments(cox_results$lower_95, y, cox_results$upper_95, y,
           col = colors[1], lwd = 2)
  axis(2, at = y, labels = cox_results$comparison, las = 1, tick = FALSE)
  text(cox_results$hazard_ratio, y + 0.25,
       labels = paste0(fmt(cox_results$hazard_ratio, 2), " (",
                       fmt(cox_results$lower_95, 2), "-", fmt(cox_results$upper_95, 2), ")"),
       cex = 0.9)
  mtext("Points: hazard ratios; bars: 95% confidence intervals; Male is the reference",
        side = 1, line = 4.7, cex = 0.72)
}, height = 5.5)
figure("schoenfeld_diagnostics", function() {
  par(mfrow = c(2, 2), mar = c(4.2, 4.5, 3, 1), oma = c(0, 0, 2, 0))
  for (j in seq_along(coef(cox))) {
    plot(ph, var = j, resid = TRUE, se = TRUE,
         xlab = "Time (days; KM-transformed spacing)",
         ylab = "Estimated coefficient over time")
    abline(h = coef(cox)[j], col = colors[2], lty = 2, lwd = 1.5)
    title(main = paste0(names(coef(cox))[j], ": PH test p = ", p_fmt(ph$table[j, "p"])),
          cex.main = 0.95)
  }
  plot.new()
  text(0, 0.9, "Reading these plots", adj = 0, font = 2)
  text(0, 0.72, "Points: scaled Schoenfeld residuals\nSolid curve: smoothed coefficient\nBands: approximate +/- 2 standard errors\nRed dashed line: fitted constant coefficient\nA horizontal trend supports proportional hazards.",
       adj = c(0, 1), cex = 0.9)
  text(0, 0.18, paste0("Global PH test p = ", p_fmt(ph$table["GLOBAL", "p"])), adj = 0)
  mtext("Proportional hazards diagnostics", outer = TRUE, font = 2)
}, width = 12, height = 9)
figure("residual_diagnostics", function() {
  par(mfrow = c(2, 2), mar = c(4.5, 4.5, 3, 1), oma = c(0, 0, 2, 0))
  plot(clean$age, partial[, "age"], pch = 16, col = adjustcolor(colors[1], 0.5),
       xlab = "Age (years)", ylab = "Component + martingale residual",
       main = "Age functional form")
  lines(lowess(clean$age, partial[, "age"]), col = colors[2], lwd = 2)
  abline(a = -coef(cox)["age"] * cox$means["age"],
         b = coef(cox)["age"], lty = 2, col = "grey40")
  plot(clean$ph.ecog, partial[, "ph.ecog"], pch = 16,
       col = adjustcolor(colors[1], 0.4), xlab = "ECOG score",
       ylab = "Component + martingale residual", main = "ECOG functional form", xaxt = "n")
  axis(1, at = sort(unique(clean$ph.ecog)))
  group_means <- aggregate(partial[, "ph.ecog"], list(score = clean$ph.ecog), mean)
  lines(group_means$score, group_means$x, type = "b", col = colors[2], lwd = 2)
  abline(a = -coef(cox)["ph.ecog"] * cox$means["ph.ecog"],
         b = coef(cox)["ph.ecog"], lty = 2, col = "grey40")
  plot(cox$linear.predictors, deviance, pch = 16, col = adjustcolor(colors[1], 0.5),
       xlab = "Fitted linear predictor", ylab = "Deviance residual",
       main = "Residual pattern and outliers")
  abline(h = 0, lty = 2, col = "grey40")
  lines(lowess(cox$linear.predictors, deviance), col = colors[2], lwd = 2)
  matplot(seq_len(nrow(clean)), dfbetas, type = "p", pch = c(16, 17, 15),
          col = c(colors, "#39804A"), cex = 0.65,
          xlab = "Cleaned observation number", ylab = "Standardized change (DFBETAS)",
          main = "Influence on fitted coefficients")
  abline(h = 0, lty = 2, col = "grey40")
  legend("topright", legend = colnames(dfbetas), pch = c(16, 17, 15),
         col = c(colors, "#39804A"), bty = "n", cex = 0.75)
  mtext("Residual diagnostics: exploratory assessment of functional form and influence",
        outer = TRUE, font = 2)
}, width = 12, height = 9)

# Save fitted objects and numeric validation for reuse and independent inspection.
stopifnot(cox$n == nrow(clean), cox$nevent == sum(clean$status),
          sum(logrank$n) == nrow(clean), sum(logrank$obs) == sum(clean$status),
          all(is.finite(as.matrix(cox_results[, c("coefficient", "hazard_ratio",
                                                   "lower_95", "upper_95", "p_value")]))),
          all(cox_results$lower_95 < cox_results$hazard_ratio),
          all(cox_results$upper_95 > cox_results$hazard_ratio),
          all(ph_tests$p_value >= 0 & ph_tests$p_value <= 1))
saveRDS(list(kaplan_meier = km, logrank = logrank, cox = cox,
             proportional_hazards = ph), out("fitted_models.rds"))
capture.output(sessionInfo(), file = out("session_info.txt"))
capture.output({
  cat("LUNG SURVIVAL ANALYSIS\n\nPreprocessing\n"); print(flow, row.names = FALSE)
  cat("\nCleaned dataset\n"); print(dataset_summary, row.names = FALSE)
  cat("\nECOG distribution\n"); print(ecog_counts, row.names = FALSE)
  cat("\nKaplan-Meier median survival (95% CI), days\n"); print(km_medians, row.names = FALSE)
  cat("\nTwo-sided log-rank test\n"); print(logrank_table, row.names = FALSE)
  cat("\nCox regression\n"); print(cox_results, row.names = FALSE)
  cat("\nCox model summary\n"); print(cox_summary)
  cat("\nProportional hazards tests (KM time transform)\n"); print(ph_tests, row.names = FALSE)
  cat("\nValidation: sample sizes, event counts, CIs, and p-value ranges passed.\n")
}, file = out("analysis_summary.txt"))

# A self-contained HTML report embeds the PNGs so it can be copied as one file.
html_escape <- function(x) {
  x <- gsub("&", "&amp;", as.character(x), fixed = TRUE)
  x <- gsub("<", "&lt;", x, fixed = TRUE)
  gsub(">", "&gt;", x, fixed = TRUE)
}
html_table <- function(d) {
  header <- paste0("<th>", html_escape(names(d)), "</th>", collapse = "")
  rows <- apply(d, 1, function(row) paste0("<tr>",
    paste0("<td>", html_escape(row), "</td>", collapse = ""), "</tr>"))
  paste0("<div class='table-wrap'><table><thead><tr>", header,
         "</tr></thead><tbody>", paste(rows, collapse = "\n"), "</tbody></table></div>")
}
base64_encode <- function(path) {
  bytes <- as.integer(readBin(path, "raw", n = file.info(path)$size))
  padding <- (3 - length(bytes) %% 3) %% 3
  b <- matrix(c(bytes, rep(0L, padding)), nrow = 3)
  indices <- rbind(b[1, ] %/% 4, (b[1, ] %% 4) * 16 + b[2, ] %/% 16,
                   (b[2, ] %% 16) * 4 + b[3, ] %/% 64, b[3, ] %% 64)
  alphabet <- strsplit("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/", "")[[1]]
  encoded <- alphabet[as.vector(indices) + 1L]
  if (padding) encoded[seq.int(length(encoded) - padding + 1, length(encoded))] <- "="
  paste0(encoded, collapse = "")
}
html_figure <- function(stem, caption) paste0("<figure><img alt='", html_escape(caption),
  "' src='data:image/png;base64,", base64_encode(out(paste0(stem, ".png"))),
  "'><figcaption>", html_escape(caption), "</figcaption></figure>")
display_cox <- data.frame(Predictor = cox_results$comparison,
  Coefficient = fmt(cox_results$coefficient), HR = fmt(cox_results$hazard_ratio),
  `95% CI` = paste0(fmt(cox_results$lower_95), " to ", fmt(cox_results$upper_95)),
  `p-value` = p_fmt(cox_results$p_value), check.names = FALSE)
display_ph <- data.frame(Term = ph_tests$term, `Chi-square` = fmt(ph_tests$chisq),
  df = ph_tests$df, `p-value` = p_fmt(ph_tests$p_value), check.names = FALSE)
display_medians <- data.frame(Sex = km_medians$group,
  `Median (days)` = fmt(km_medians$median_days, 0),
  `95% CI (days)` = paste0(fmt(km_medians$lower_95, 0), " to ",
                           fmt(km_medians$upper_95, 0)), check.names = FALSE)
global_p <- ph$table["GLOBAL", "p"]
flagged <- ph_tests$term[ph_tests$term != "GLOBAL" & ph_tests$p_value < 0.05]
ph_interpretation <- if (global_p < 0.05) {
  "The global test indicates evidence against proportional hazards at the 0.05 level. The constant hazard ratios require caution; time-varying effects or stratification warrant investigation."
} else {
  "The global test does not detect evidence against proportional hazards at the 0.05 level. This does not prove the assumption; assess the residual trends as well."
}
if (length(flagged)) ph_interpretation <- paste(ph_interpretation,
  "Individual terms with p < 0.05:", paste(flagged, collapse = ", "), ".")
female <- cox_results[cox_results$term == "sexFemale", ]
ecog <- cox_results[cox_results$term == "ph.ecog", ]
age <- cox_results[cox_results$term == "age", ]
report <- c(
  "<!doctype html><html lang='en'><head><meta charset='utf-8'>",
  "<meta name='viewport' content='width=device-width,initial-scale=1'>",
  "<title>Lung survival analysis</title><style>",
  "body{font:16px/1.6 system-ui,sans-serif;color:#1f2937;max-width:1050px;margin:40px auto;padding:0 24px}h1,h2{line-height:1.2}h2{margin-top:40px}table{border-collapse:collapse;width:100%;font-size:14px}th,td{text-align:left;padding:9px 12px;border-bottom:1px solid #dbe1e8}th{background:#edf3f8}img{width:100%;height:auto}figure{margin:24px 0}figcaption,.muted{color:#526171;font-size:14px}.table-wrap{overflow:auto}.highlight{background:#edf3f8;padding:18px;border-left:4px solid #2369A0}code{background:#f0f3f5;padding:2px 5px}</style></head><body>",
  "<h1>Survival analysis of the NCCTG lung dataset</h1>",
  paste0("<p class='muted'>Generated ", format(Sys.Date(), "%Y-%m-%d"),
         " using ", html_escape(R.version.string), "; survival ", packageVersion("survival"), ".</p>"),
  paste0("<p class='highlight'><strong>", nrow(clean), " participants; ", sum(clean$status),
         " deaths; ", sum(clean$status == 0), " censored.</strong> The unadjusted two-sided log-rank test gives chi-square = ",
         fmt(logrank$chisq), " (df = ", logrank_df, "), p = ", p_fmt(logrank_p), ".</p>"),
  "<h2>Data and preprocessing</h2>",
  "<p>The source is <code>survival::lung</code>, an observational dataset of patients with advanced lung cancer. Only time, status, age, sex, and ph.ecog are retained. Complete cases are selected before checking positive finite time, source status in {1, 2}, and source sex in {1, 2}. Source status 2 becomes death = 1; source status 1 becomes censored = 0. Sex is a factor with Male as the reference level.</p>",
  html_table(flow), html_table(dataset_summary),
  "<p>Time is measured in days; age in years. Higher ECOG scores indicate poorer performance. The median observed time above combines event and censoring times and is not a reverse-KM estimate of median follow-up.</p>",
  "<h2>Kaplan-Meier survival and log-rank test</h2>",
  "<p>Sex-specific survival estimates use pointwise 95% log-log confidence intervals. The standard log-rank test (rho = 0) uses a chi-square reference distribution to detect differences in either direction; its p-value is not doubled.</p>",
  html_table(display_medians),
  html_figure("kaplan_meier_by_sex", "Kaplan-Meier survival, confidence intervals, censoring marks, and numbers at risk."),
  "<h2>Multivariable Cox regression</h2>",
  "<p>Model: <code>Surv(time, status) ~ age + sex + ph.ecog</code>. Tied event times use the Efron method. Coefficient tests and 95% confidence intervals use Wald inference. Age and ECOG score enter as numeric predictors with linear effects on log hazard; sex is categorical.</p>",
  html_table(display_cox),
  paste0("<p>After adjustment, Female vs Male has HR ", fmt(female$hazard_ratio),
         " (95% CI ", fmt(female$lower_95), " to ", fmt(female$upper_95),
         "). Each one-point higher ECOG score has HR ", fmt(ecog$hazard_ratio),
         "; each additional year of age has HR ", fmt(age$hazard_ratio),
         ". These describe associations with the instantaneous death hazard, not survival probabilities or causal effects.</p>"),
  html_figure("cox_forest_plot", "Adjusted hazard ratios and 95% confidence intervals on a logarithmic scale."),
  "<h2>Proportional hazards and residual diagnostics</h2>",
  "<p>Schoenfeld residual score tests use <code>cox.zph(transform = 'km', terms = TRUE, global = TRUE)</code>. The global test jointly checks time-varying coefficients. Individual tests are exploratory and are not adjusted for multiple comparisons.</p>",
  html_table(display_ph), paste0("<p>", ph_interpretation, "</p>"),
  html_figure("schoenfeld_diagnostics", "Scaled Schoenfeld residuals, smoothed coefficient trends, approximate uncertainty bands, and constant coefficient reference lines."),
  html_figure("residual_diagnostics", "Component-plus-martingale residuals for numeric functional form, deviance residuals, and standardized DFBETA influence measures."),
  "<p>For functional form plots, red curves or connected means can be compared with the dashed fitted linear components, centered as in the model. ECOG has few discrete levels, and only one participant has score 3, so the connected group means are descriptive. Deviance plots flag unusual outcomes; DFBETAS flag observations that may affect coefficients. These plots guide investigation and do not supply a formal pass/fail assessment or justify automatic deletion.</p>",
  "<h2>Interpretation and limitations</h2>",
  "<p>The analysis assumes independent observations, non-informative censoring conditional on the modeled covariates, proportional hazards, and correctly specified numeric effects. Schoenfeld diagnostics address proportional hazards only. Missing-data selection and censoring mechanisms are not established by these diagnostics. Complete-case selection excludes one record in the supplied dataset. The adjusted Cox associations and unadjusted Kaplan-Meier comparison answer different questions.</p>",
  "<h2>Reproduction and saved outputs</h2>",
  "<p>Run <code>Rscript --vanilla survival_workflow.R</code>, optionally followed by an output directory. The script needs only base R and the survival package. This HTML report embeds its figures and can be shared as a single file. The output directory also contains PNG/PDF figures, full-precision CSV results, the cleaned data, saved model objects, a text summary, and session information. No random sampling is used.</p>",
  "<p>Validation checks confirm consistent sample and event counts, finite model estimates, ordered confidence intervals, and valid PH p-values. See <code>analysis_summary.txt</code> and <code>session_info.txt</code> for model output and the execution environment.</p>",
  "<p>References: <a href='https://stat.ethz.ch/R-manual/R-devel/library/survival/html/lung.html'>survival: lung dataset documentation</a>; <a href='https://stat.ethz.ch/R-manual/R-devel/library/survival/html/cox.zph.html'>survival: cox.zph documentation</a>.</p>",
  "</body></html>"
)
writeLines(report, out("survival_analysis_report.html"), useBytes = TRUE)
cat(paste(readLines(out("analysis_summary.txt")), collapse = "\n"), "\n")
cat("\nReport and artifacts written to:", output_dir, "\n")
