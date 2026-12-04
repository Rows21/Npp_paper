# End-to-end survival analysis of survival::lung.
# Run: Rscript --vanilla survival_workflow.R [output_directory]
# Dependencies: base/recommended R packages only (survival, splines).
options(stringsAsFactors = FALSE, width = 110)
if (!requireNamespace("survival", quietly = TRUE)) {
  stop("Install the required package first: install.packages('survival')")
}
suppressPackageStartupMessages(library(survival))
args <- commandArgs(trailingOnly = TRUE)
out <- if (length(args)) args[1L] else "results"
dir.create(out, recursive = TRUE, showWarnings = FALSE)
save_csv <- function(x, name) write.csv(x, file.path(out, name), row.names = FALSE, na = "")
fmt_p <- function(p) ifelse(p < 0.0001, formatC(p, format = "e", digits = 2),
                          formatC(p, format = "f", digits = 4))

# 1. Load and clean only the five required variables.
# lung is also distributed under the historical dataset alias 'cancer'.
data_env <- new.env()
data("cancer", package = "survival", envir = data_env)
raw <- data_env$lung
if (is.null(raw)) stop("The survival package did not provide the lung dataset.")
vars <- c("time", "status", "age", "sex", "ph.ecog")
selected <- raw[, vars]
complete <- complete.cases(selected)
valid <- complete & is.finite(selected$time) & selected$time > 0 &
  selected$status %in% c(1, 2) & selected$sex %in% c(1, 2)
source_row <- which(valid)
clean <- selected[valid, , drop = FALSE]
clean$status <- as.integer(clean$status == 2L)
clean$sex <- factor(clean$sex, levels = c(1, 2), labels = c("Male", "Female"))
rownames(clean) <- NULL
stopifnot(nrow(clean) > 0, !anyNA(clean), all(clean$time > 0),
          all(clean$status %in% 0:1), all(table(clean$sex) > 0))
save_csv(clean, "cleaned_lung.csv")
attrition <- data.frame(
  stage = c("Original data", "Excluded: missing required values",
            "Excluded: invalid time/status/sex among complete cases", "Cleaned data"),
  n = c(nrow(raw), sum(!complete), sum(complete & !valid), nrow(clean)))
save_csv(attrition, "data_cleaning.csv")
group_summary <- function(d, label) data.frame(
  group = label, n = nrow(d), events = sum(d$status), censored = sum(d$status == 0L),
  age_mean = mean(d$age), age_sd = sd(d$age), age_median = median(d$age),
  ecog_median = median(d$ph.ecog), time_min_days = min(d$time),
  time_max_days = max(d$time))
sample_summary <- do.call(rbind, c(list(group_summary(clean, "Overall")),
  lapply(levels(clean$sex), function(s) group_summary(clean[clean$sex == s, ], s))))
save_csv(sample_summary, "sample_summary.csv")
ecog_distribution <- as.data.frame(table(sex = clean$sex, ph.ecog = clean$ph.ecog))
save_csv(ecog_distribution, "ecog_distribution.csv")

# 2. Kaplan-Meier estimation and the two-sided log-rank comparison (rho = 0).
km <- survfit(Surv(time, status) ~ sex, data = clean, conf.type = "log-log")
km_table <- as.data.frame(summary(km)$table)
km_summary <- data.frame(
  sex = sub("^sex=", "", rownames(km_table)), n = km_table$records,
  events = km_table$events, median_days = km_table$median,
  median_lower_95 = km_table[["0.95LCL"]], median_upper_95 = km_table[["0.95UCL"]])
save_csv(km_summary, "km_medians.csv")
ks <- summary(km, censored = TRUE)
save_csv(data.frame(sex = sub("^sex=", "", as.character(ks$strata)), time_days = ks$time,
  n_risk = ks$n.risk, n_events = ks$n.event, n_censored = ks$n.censor,
  survival = ks$surv, std_error = ks$std.err, lower_95 = ks$lower, upper_95 = ks$upper),
  "km_estimates.csv")
logrank <- survdiff(Surv(time, status) ~ sex, data = clean, rho = 0)
lr_df <- length(logrank$n) - 1L
lr_p <- pchisq(logrank$chisq, df = lr_df, lower.tail = FALSE)
logrank_table <- data.frame(test = "Two-sided log-rank", chisq = logrank$chisq,
                           df = lr_df, p_value = lr_p)
save_csv(logrank_table, "logrank_test.csv")
risk_times <- seq(0, floor(max(clean$time) / 200) * 200, by = 200)
risk_summary <- summary(km, times = risk_times, extend = FALSE)
save_csv(data.frame(sex = sub("^sex=", "", as.character(risk_summary$strata)),
  time_days = risk_summary$time, n_risk = risk_summary$n.risk), "numbers_at_risk.csv")

# 3. Multivariable Cox model; explicit reference coding and Efron handling of ties.
contrasts(clean$sex) <- contr.treatment(levels(clean$sex), base = 1)
cox <- coxph(Surv(time, status) ~ age + sex + ph.ecog, data = clean,
             ties = "efron", x = TRUE, y = TRUE, model = TRUE, na.action = na.fail)
cs <- summary(cox)
labels <- c(age = "Age (per year)", sexFemale = "Female vs Male", ph.ecog = "ECOG score (per point)")
cox_results <- data.frame(
  term = rownames(cs$coefficients), comparison = unname(labels[rownames(cs$coefficients)]),
  coefficient = cs$coefficients[, "coef"], standard_error = cs$coefficients[, "se(coef)"],
  hazard_ratio = cs$conf.int[, "exp(coef)"], lower_95 = cs$conf.int[, "lower .95"],
  upper_95 = cs$conf.int[, "upper .95"], z = cs$coefficients[, "z"],
  p_value = cs$coefficients[, "Pr(>|z|)"], row.names = NULL)
save_csv(cox_results, "cox_results.csv")
save_csv(data.frame(n = cox$n, events = cox$nevent,
  likelihood_ratio_chisq = unname(cs$logtest["test"]),
  likelihood_ratio_df = unname(cs$logtest["df"]),
  likelihood_ratio_p = unname(cs$logtest["pvalue"]),
  concordance = unname(cs$concordance["C"]),
  concordance_se = unname(cs$concordance["se(C)"])), "model_summary.csv")

# 4. PH score tests and scaled Schoenfeld residuals using KM-transformed time.
ph <- cox.zph(cox, transform = "km", terms = TRUE, global = TRUE)
ph_results <- data.frame(term = rownames(ph$table), chisq = ph$table[, "chisq"],
                         df = ph$table[, "df"], p_value = ph$table[, "p"], row.names = NULL)
save_csv(ph_results, "proportional_hazards_tests.csv")
save_csv(data.frame(event_time_days = ph$time, transformed_time = ph$x, ph$y,
                    check.names = FALSE), "scaled_schoenfeld_residuals.csv")
martingale <- residuals(cox, type = "martingale")
deviance <- residuals(cox, type = "deviance")
dfbetas <- residuals(cox, type = "dfbetas")
colnames(dfbetas) <- names(coef(cox))
max_influence <- apply(abs(dfbetas), 1L, max)
influence_cutoff <- 2 / sqrt(nrow(clean))
diagnostics <- data.frame(source_row = source_row, clean_row = seq_len(nrow(clean)),
  linear_predictor = cox$linear.predictors, martingale = martingale, deviance = deviance,
  max_abs_dfbetas = max_influence, influence_flag = max_influence > influence_cutoff,
  dfbetas, check.names = FALSE)
save_csv(diagnostics, "observation_diagnostics.csv")

# Exploratory checks of the linear log-hazard specification, holding other terms fixed.
# ECOG is ordinal; the factor comparison avoids imposing equal increments.
age_spline <- coxph(Surv(time, status) ~ splines::ns(age, df = 3) + sex + ph.ecog,
                   data = clean, ties = "efron", na.action = na.fail)
ecog_factor <- coxph(Surv(time, status) ~ age + sex + factor(ph.ecog),
                    data = clean, ties = "efron", na.action = na.fail)
compare_form <- function(fit, name) {
  statistic <- 2 * (as.numeric(logLik(fit)) - as.numeric(logLik(cox)))
  extra_df <- attr(logLik(fit), "df") - attr(logLik(cox), "df")
  data.frame(check = name, chisq = statistic, df = extra_df,
             p_value = pchisq(statistic, df = extra_df, lower.tail = FALSE))
}
functional_checks <- rbind(compare_form(age_spline, "Age: natural spline (3 df) vs linear"),
                           compare_form(ecog_factor, "ECOG: categorical vs linear"))
save_csv(functional_checks, "functional_form_checks.csv")

# Publication-friendly base R figures; PNGs plus a combined vector PDF.
colors <- c("#23689B", "#B04A60")
set_style <- function() par(family = "sans", col = "#253347", col.axis = "#4A5568",
  col.lab = "#253347", col.main = "#17263C", las = 1, bty = "l", cex = 1)
draw_km <- function() {
  set_style()
  layout(matrix(1:2, ncol = 1), heights = c(4.3, 1.1))
  par(mar = c(3.6, 4.6, 4, 1.8))
  plot(km, col = colors, lty = 1:2, lwd = 2.3, conf.int = TRUE, mark.time = TRUE,
       xlab = "Survival time (days)", ylab = "Survival probability", ylim = c(0, 1),
       xlim = c(0, max(clean$time)), xaxs = "i", yaxs = "i",
       main = "Kaplan-Meier survival by sex")
  legend("topright", legend = levels(clean$sex), col = colors, lty = 1:2,
         lwd = 2.3, bty = "n", inset = 0.02)
  mtext(sprintf("95%% pointwise confidence intervals; ticks indicate censoring | Log-rank p = %s", fmt_p(lr_p)),
        side = 3, line = 0.4, cex = 0.78)
  par(mar = c(2.1, 4.6, 1.2, 1.8))
  plot(NA, xlim = c(0, max(clean$time)), ylim = c(0.5, 2.5), axes = FALSE,
       xlab = "", ylab = "", xaxs = "i")
  mtext("Number at risk", side = 3, line = 0.1, adj = 0, cex = 0.9)
  axis(1, at = risk_times, tick = FALSE, cex.axis = 0.85)
  for (i in seq_along(colors)) {
    s <- levels(clean$sex)[i]
    idx <- as.character(risk_summary$strata) == paste0("sex=", s)
    text(risk_summary$time[idx], 3 - i, risk_summary$n.risk[idx], col = colors[i], cex = 0.9, xpd = NA)
    mtext(s, side = 2, at = 3 - i, line = 1.2, las = 1, col = colors[i], cex = 0.85)
  }
  layout(1)
}
draw_forest <- function() {
  set_style()
  par(mar = c(5, 11, 4, 2))
  yy <- rev(seq_len(nrow(cox_results)))
  plot(cox_results$hazard_ratio, yy, log = "x", xlim = c(0.35, 2.8),
       ylim = c(0.5, 3.8), yaxt = "n", xaxt = "n", pch = 18, cex = 1.8,
       col = colors[1], xlab = "Adjusted hazard ratio (log scale)", ylab = "",
       main = "Multivariable Cox regression")
  axis(1, at = c(0.4, 0.5, 0.75, 1, 1.5, 2, 2.5), labels = c("0.4", "0.5", "0.75", "1", "1.5", "2", "2.5"))
  axis(2, at = yy, labels = cox_results$comparison, tick = FALSE, las = 1, cex.axis = 0.9)
  abline(v = 1, lty = 2, col = "#9CA3AF")
  segments(cox_results$lower_95, yy, cox_results$upper_95, yy, lwd = 2, col = colors[1])
  points(cox_results$hazard_ratio, yy, pch = 18, cex = 1.8, col = colors[1])
  text(cox_results$hazard_ratio, yy + 0.24,
       sprintf("%.2f (%.2f-%.2f); p = %s", cox_results$hazard_ratio,
               cox_results$lower_95, cox_results$upper_95, fmt_p(cox_results$p_value)), cex = 0.83)
  mtext(sprintf("n = %d; deaths = %d | Bars show 95%% Wald confidence intervals", cox$n, cox$nevent),
        side = 3, line = 0.4, cex = 0.85)
}
draw_schoenfeld <- function() {
  set_style()
  par(mfrow = c(1, 3), mar = c(4.4, 4.3, 3.4, 1), oma = c(1, 0, 2, 0))
  for (i in seq_len(ncol(ph$y))) {
    plot(ph, var = i, resid = TRUE, se = TRUE, cex = 0.55, pch = 16,
         col = colors[1], lwd = 1.8, xlab = "Time (days; KM-transformed spacing)",
         ylab = "Estimated coefficient beta(t)")
    abline(h = coef(cox)[i], lty = 3, col = colors[2])
    title(main = sprintf("%s | p = %s", colnames(ph$y)[i], fmt_p(ph$table[i, "p"])), cex.main = 0.95)
  }
  mtext("Proportional hazards: scaled Schoenfeld residuals", outer = TRUE, line = 0.4, cex = 1.15, font = 2)
  mtext("Smooth curves with +/- 2 SE bands; dotted horizontal lines show fitted constant coefficients.",
        outer = TRUE, side = 1, line = 0, cex = 0.8)
}
draw_residuals <- function() {
  set_style()
  par(mfrow = c(2, 2), mar = c(4.3, 4.4, 3, 1.3), oma = c(1, 0, 2, 0))
  plot(clean$age, martingale, pch = 16, col = adjustcolor(colors[1], 0.55),
       xlab = "Age (years)", ylab = "Martingale residual", main = "Age functional form")
  abline(h = 0, lty = 3, col = "gray60")
  lines(lowess(clean$age, martingale), col = colors[2], lwd = 2)
  boxplot(martingale ~ clean$ph.ecog, col = "#DBE8F2", xlab = "ECOG score",
          ylab = "Martingale residual", main = "ECOG functional form")
  abline(h = 0, lty = 3, col = "gray60")
  plot(cox$linear.predictors, deviance, pch = 16, col = adjustcolor(colors[1], 0.55),
       xlab = "Fitted linear predictor", ylab = "Deviance residual", main = "Deviance residuals",
       ylim = range(deviance) + c(0, 0.12 * diff(range(deviance))))
  abline(h = 0, lty = 3, col = "gray60")
  largest <- order(abs(deviance), decreasing = TRUE)[1:3]
  text(cox$linear.predictors[largest], deviance[largest], labels = source_row[largest], pos = 3, cex = 0.75)
  plot(source_row, max_influence, type = "h", col = colors[1],
       xlab = "Original dataset row", ylab = "Maximum absolute DFBETAS", main = "Observation influence",
       ylim = c(0, 1.16 * max(max_influence)))
  abline(h = influence_cutoff, lty = 2, col = colors[2])
  largest <- order(max_influence, decreasing = TRUE)[1:3]
  text(source_row[largest], max_influence[largest], labels = source_row[largest], pos = 3, cex = 0.75)
  mtext("Residual and influence diagnostics", outer = TRUE, line = 0.4, cex = 1.15, font = 2)
  mtext("Row labels refer to the original lung data; influence threshold 2/sqrt(n) is exploratory.",
        outer = TRUE, side = 1, line = 0, cex = 0.8)
}
plotters <- list(kaplan_meier = draw_km, cox_forest = draw_forest,
                 schoenfeld_diagnostics = draw_schoenfeld, residual_diagnostics = draw_residuals)
dimensions <- list(c(10, 8), c(10, 6), c(15, 5.8), c(11, 9))
for (i in seq_along(plotters)) {
  png(file.path(out, paste0(names(plotters)[i], ".png")),
      width = dimensions[[i]][1], height = dimensions[[i]][2], units = "in", res = 180)
  tryCatch(plotters[[i]](), finally = dev.off())
}
pdf(file.path(out, "survival_analysis_plots.pdf"), width = 12, height = 8, onefile = TRUE)
tryCatch(for (draw in plotters) draw(), finally = dev.off())

# Save fitted objects and the exact execution environment for reproducibility.
saveRDS(list(data = clean, source_row = source_row, km = km, logrank = logrank,
             cox = cox, ph = ph, age_spline = age_spline, ecog_factor = ecog_factor),
        file.path(out, "analysis_objects.rds"))
capture.output(sessionInfo(), file = file.path(out, "session_info.txt"))
global_p <- ph_results$p_value[ph_results$term == "GLOBAL"]
ph_message <- if (global_p < 0.05) {
  "The global test indicates evidence against proportional hazards at alpha = 0.05. Interpret constant hazard ratios cautiously and consider time-varying effects."
} else {
  "The global test does not detect a departure from proportional hazards at alpha = 0.05. This is not proof of proportional hazards; inspect each term and the smooth diagnostic curves."
}
flagged_terms <- ph_results$term[ph_results$term != "GLOBAL" & ph_results$p_value < 0.05]
if (length(flagged_terms)) ph_message <- paste(ph_message, "Terms with p < 0.05:", paste(flagged_terms, collapse = ", "))
female <- cox_results[cox_results$term == "sexFemale", ]
ecog <- cox_results[cox_results$term == "ph.ecog", ]
age <- cox_results[cox_results$term == "age", ]
interpretation <- sprintf(paste0(
  "Female versus Male: adjusted HR %.3f (95%% CI %.3f-%.3f; p = %s). ",
  "Each one-point increase in ECOG score: adjusted HR %.3f (95%% CI %.3f-%.3f; p = %s). ",
  "Each additional year of age: adjusted HR %.3f (95%% CI %.3f-%.3f; p = %s)."),
  female$hazard_ratio, female$lower_95, female$upper_95, fmt_p(female$p_value),
  ecog$hazard_ratio, ecog$lower_95, ecog$upper_95, fmt_p(ecog$p_value),
  age$hazard_ratio, age$lower_95, age$upper_95, fmt_p(age$p_value))
text_report <- capture.output({
  cat("SURVIVAL ANALYSIS: survival::lung\n\nDATA CLEANING\n"); print(attrition, row.names = FALSE)
  cat("\nCLEANED SAMPLE\n"); print(sample_summary, row.names = FALSE)
  cat("\nKAPLAN-MEIER MEDIANS (days; 95% confidence intervals)\n"); print(km_summary, row.names = FALSE)
  cat("\nTWO-SIDED LOG-RANK TEST\n"); print(logrank_table, row.names = FALSE)
  cat("\nCOX MODEL: Surv(time, status) ~ age + sex + ph.ecog\n")
  cat("Male reference; age per year; ECOG per point; Efron ties; 95% Wald intervals.\n")
  print(cox_results, row.names = FALSE)
  cat("\n", interpretation, "\n", sep = "")
  cat("\nPROPORTIONAL HAZARDS TESTS (KM time transformation)\n"); print(ph_results, row.names = FALSE)
  cat("\n", ph_message, "\n", sep = "")
  cat("Smooth curves show some time variation, including non-monotonic age/ECOG patterns;\n")
  cat("the formal tests target trends under the selected time transformation.\n")
  cat("\nEXPLORATORY FUNCTIONAL FORM CHECKS\n"); print(functional_checks, row.names = FALSE)
  cat(sprintf("\nInfluence screening: %d observations exceed 2/sqrt(n) = %.4f; no observations removed.\n",
              sum(diagnostics$influence_flag), influence_cutoff))
  cat("\nComplete-case observational analysis; associations are not causal.\n")
  cat("Assumes independent subjects and non-informative censoring conditional on modeled covariates.\n")
  cat("Age/ECOG effects are linear in log hazard; exploratory specification checks are unadjusted.\n")
  cat("ECOG category 3 is sparse; its categorical comparison should be interpreted cautiously.\n")
})
writeLines(text_report, file.path(out, "analysis_report.txt"))

# HTML report needs no rendering packages; keep it beside the linked PNG files.
escape_html <- function(x) {
  x <- gsub("&", "&amp;", as.character(x), fixed = TRUE)
  x <- gsub("<", "&lt;", x, fixed = TRUE)
  gsub(">", "&gt;", x, fixed = TRUE)
}
html_table <- function(d) {
  cells <- lapply(d, function(x) if (is.numeric(x)) format(x, digits = 5, trim = TRUE) else x)
  rows <- vapply(seq_len(nrow(d)), function(i) paste0("<tr>", paste0("<td>",
    escape_html(vapply(cells, `[`, character(1), i)), "</td>", collapse = ""), "</tr>"), character(1))
  paste0("<div class='table'><table><thead><tr>", paste0("<th>", escape_html(names(d)),
    "</th>", collapse = ""), "</tr></thead><tbody>", paste(rows, collapse = ""), "</tbody></table></div>")
}
html <- c("<!doctype html><html lang='en'><head><meta charset='utf-8'>",
  "<meta name='viewport' content='width=device-width, initial-scale=1'><title>Lung survival analysis</title>",
  "<style>body{font:16px/1.6 system-ui,sans-serif;color:#253347;background:#f4f6fa;margin:0}main{max-width:1120px;margin:32px auto;padding:36px;background:white;border-radius:12px}h1,h2{color:#17263c}h2{margin-top:36px}img{width:100%;height:auto}table{border-collapse:collapse;width:100%;font-size:14px}th,td{padding:10px 12px;border-bottom:1px solid #dce2eb;text-align:left;white-space:nowrap}th{background:#edf3f8}.table{overflow-x:auto}.lead{font-size:20px}.note{padding:16px;background:#edf3f8;border-radius:8px}a{color:#23689b}code{background:#edf3f8;padding:2px 5px}@media print{body{background:white}main{margin:0;padding:0}h2{break-after:avoid}img,table{break-inside:avoid}}</style></head><body><main>",
  "<h1>Survival in the NCCTG lung dataset</h1>",
  sprintf("<p class='lead'>%d patients &middot; %d deaths &middot; %d censored observations</p>",
          nrow(clean), sum(clean$status), sum(clean$status == 0)),
  "<p>Complete-case Kaplan&ndash;Meier analysis by sex and multivariable Cox regression adjusted for age, sex, and physician-rated ECOG performance score.</p>",
  "<h2>Data preparation</h2>", html_table(attrition),
  "<p>Only time, status, age, sex, and ph.ecog are retained. Original status 2 becomes death (1), and status 1 becomes censored (0). Sex is a factor with Male as the reference level. Time is in days; age is in years.</p>",
  html_table(sample_summary), "<h2>Kaplan&ndash;Meier estimates and log-rank comparison</h2>",
  html_table(km_summary), html_table(logrank_table),
  "<img src='kaplan_meier.png' alt='Kaplan-Meier survival by sex with confidence intervals and numbers at risk'>",
  "<p>The log-rank test compares the two survival distributions without covariate adjustment; its chi-square p-value corresponds to a two-sided comparison.</p>",
  "<h2>Adjusted Cox proportional hazards model</h2>",
  "<p><code>Surv(time, status) ~ age + sex + ph.ecog</code>. Efron handling of tied event times; two-sided Wald tests and 95% Wald confidence intervals. Age and ECOG are numeric, with effects per year and per score point.</p>",
  html_table(cox_results), "<img src='cox_forest.png' alt='Adjusted hazard ratios with 95 percent confidence intervals'>",
  paste0("<p>", interpretation, "</p>"),
  "<h2>Proportional hazards diagnostics</h2>", html_table(ph_results),
  paste0("<p class='note'>", ph_message, "</p>"),
  "<p>Grambsch&ndash;Therneau score tests use the Kaplan&ndash;Meier transformation of time. A horizontal coefficient curve is consistent with proportional hazards; the smooth curves have approximate two-standard-error bands.</p>",
  "<p>The smooth curves show some time variation, including non-monotonic age/ECOG patterns. The formal tests target trends under the selected time transformation, so visual patterns still merit attention even when their p-values exceed 0.05.</p>",
  "<img src='schoenfeld_diagnostics.png' alt='Scaled Schoenfeld residual plots for age, sex, and ECOG'>",
  "<h2>Functional form and observation diagnostics</h2>", html_table(functional_checks),
  "<p>The age check compares a natural spline with three degrees of freedom against a linear effect. The ECOG check compares categorical scores against a linear ordinal effect. These are exploratory likelihood-ratio tests, unadjusted for multiple testing; ECOG category 3 is sparse.</p>",
  sprintf("<p>%d observations exceed the exploratory influence threshold 2/sqrt(n) = %.4f. Flags invite inspection and do not automatically justify exclusion. No observations were removed based on model diagnostics.</p>", sum(diagnostics$influence_flag), influence_cutoff),
  "<img src='residual_diagnostics.png' alt='Martingale, deviance, and DFBETAS influence diagnostics'>",
  "<h2>Interpretation and limits</h2><p>Adjusted hazard ratios describe associations conditional on the included covariates. They do not establish causation. The analysis assumes independent subjects and non-informative censoring conditional on relevant covariates. Complete-case selection may introduce bias; nonsignificant diagnostic tests do not establish that all model assumptions hold.</p>",
  "<h2>Reproduce and inspect</h2><p>Run <code>Rscript --vanilla survival_workflow.R</code> from the project directory. An optional first argument specifies the output directory. Requires the R survival package; no external dataset download or report-rendering packages are needed.</p>",
  "<p><a href='analysis_report.txt'>Text results</a> &middot; <a href='survival_analysis_plots.pdf'>All figures (PDF)</a> &middot; <a href='session_info.txt'>R session information</a> &middot; <a href='cleaned_lung.csv'>Cleaned dataset</a></p>",
  "<p>Sources: <a href='https://stat.ethz.ch/R-manual/R-devel/library/survival/html/lung.html'>lung dataset documentation</a>; <a href='https://stat.ethz.ch/R-manual/R-devel/library/survival/html/cox.zph.html'>cox.zph documentation</a>; <a href='https://stat.ethz.ch/R-manual/R-devel/library/survival/html/plot.cox.zph.html'>Schoenfeld plotting documentation</a>.</p>",
  sprintf("<p>Executed with %s; survival %s.</p>", escape_html(R.version.string), packageVersion("survival")),
  "</main></body></html>")
writeLines(html, file.path(out, "analysis_report.html"))
cat(paste(text_report, collapse = "\n"), "\n")
cat("\nOutputs saved to:", normalizePath(out), "\n")
