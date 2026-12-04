# End-to-end analysis of survival::lung. Requires only R and survival.
# Run: Rscript --vanilla survival_workflow.R [output_directory]
# Existing generated files in the output directory are replaced on rerun.

options(stringsAsFactors = FALSE, warn = 1)
if (!requireNamespace("survival", quietly = TRUE)) {
  stop("Install the required package first: install.packages('survival')")
}
suppressPackageStartupMessages(library(survival))
args <- commandArgs(trailingOnly = TRUE)
script_arg <- grep("^--file=", commandArgs(), value = TRUE)
script_dir <- if (length(script_arg)) {
  dirname(normalizePath(sub("^--file=", "", script_arg[1]), mustWork = TRUE))
} else getwd()
out_dir <- if (length(args)) args[1] else file.path(script_dir, "results")
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)
out_dir <- normalizePath(out_dir, mustWork = TRUE)
write_csv <- function(x, name) {
  write.csv(x, file.path(out_dir, name), row.names = FALSE, na = "")
}
fmt_p <- function(x) ifelse(x < 0.0001, "<0.0001", sprintf("%.4f", x))

# 1. Load the package dataset; exclude missing/invalid values BEFORE recoding.
raw <- survival::lung[, c("time", "status", "age", "sex", "ph.ecog")]
complete <- complete.cases(raw)
finite <- Reduce(`&`, lapply(raw, is.finite))
valid <- finite & raw$time > 0 & raw$status %in% c(1, 2) &
  raw$sex %in% c(1, 2)
valid[is.na(valid)] <- FALSE
keep <- complete & valid
clean <- raw[keep, , drop = FALSE]
clean$status <- as.integer(clean$status == 2)
clean$sex <- factor(clean$sex, levels = c(1, 2), labels = c("Male", "Female"))
rownames(clean) <- NULL
stopifnot(nrow(clean) > 0, all(complete.cases(clean)),
          all(clean$time > 0), all(clean$status %in% c(0L, 1L)),
          identical(levels(clean$sex), c("Male", "Female")),
          all(table(clean$sex) > 0), sum(clean$status) > 0)
flow <- data.frame(
  stage = c("Original dataset", "Excluded: missing required variable(s)",
            "Excluded: invalid values among complete cases", "Cleaned dataset"),
  n = c(nrow(raw), sum(!complete), sum(complete & !valid), nrow(clean))
)
excluded <- which(!keep)
exclusions <- data.frame(source_row = excluded,
  reason = ifelse(!complete[excluded], "Missing required variable(s)",
                  "Nonfinite value, nonpositive time, or invalid status/sex code"))
describe <- function(d, group) data.frame(
  group = group, n = nrow(d), events = sum(d$status),
  censored = sum(d$status == 0),
  age_mean = mean(d$age), age_sd = sd(d$age),
  age_median = median(d$age), age_min = min(d$age), age_max = max(d$age),
  followup_median_days = median(d$time),
  followup_min_days = min(d$time), followup_max_days = max(d$time)
)
descriptive <- do.call(rbind, c(list(describe(clean, "Overall")),
  lapply(levels(clean$sex), function(g) describe(clean[clean$sex == g, ], g))))
ecog_counts <- as.data.frame(table(sex = clean$sex, ph.ecog = clean$ph.ecog))
write_csv(clean, "cleaned_lung.csv")
write_csv(flow, "preprocessing_flow.csv")
write_csv(exclusions, "excluded_observations.csv")
write_csv(descriptive, "descriptive_summary.csv")
write_csv(ecog_counts, "ecog_by_sex.csv")

# 2. Kaplan-Meier estimates and an omnibus two-sided log-rank comparison.
km <- survfit(Surv(time, status) ~ sex, data = clean,
              conf.type = "log-log", conf.int = 0.95, na.action = na.fail)
logrank <- survdiff(Surv(time, status) ~ sex, data = clean,
                   rho = 0, na.action = na.fail)
logrank_df <- length(logrank$n) - 1L
logrank_table <- data.frame(test = "Two-sided log-rank (rho = 0)",
  chi_square = unname(logrank$chisq), df = logrank_df,
  p_value = pchisq(logrank$chisq, df = logrank_df, lower.tail = FALSE))
# Do not double this p-value: the chi-square test already detects either direction.
km_summary <- summary(km, censored = TRUE)
km_curve <- data.frame(group = sub("^sex=", "", km_summary$strata),
  time_days = km_summary$time, n_risk = km_summary$n.risk,
  n_events = km_summary$n.event, n_censored = km_summary$n.censor,
  survival = km_summary$surv, std_error = km_summary$std.err,
  lower_95 = km_summary$lower, upper_95 = km_summary$upper)
km_table <- as.data.frame(summary(km)$table)
km_medians <- data.frame(group = sub("^sex=", "", rownames(km_table)),
  n = km_table$records, events = km_table$events,
  median_days = km_table$median, lower_95 = km_table[["0.95LCL"]],
  upper_95 = km_table[["0.95UCL"]], row.names = NULL)
risk_times <- seq(0, floor(max(clean$time) / 200) * 200, by = 200)
risk_table <- expand.grid(time_days = risk_times, group = levels(clean$sex))
risk_table$n_risk <- mapply(function(t, g) {
  sum(clean$sex == g & clean$time >= t)
}, risk_table$time_days, risk_table$group)
write_csv(logrank_table, "logrank_test.csv")
write_csv(km_curve, "kaplan_meier_estimates.csv")
write_csv(km_medians, "median_survival_by_sex.csv")
write_csv(risk_table, "numbers_at_risk.csv")

# 3. Prespecified adjusted Cox model. Age and ECOG enter linearly on log hazard.
# Male is the sex reference category; Efron handles tied event times.
cox <- coxph(Surv(time, status) ~ age + sex + ph.ecog,
             data = clean, ties = "efron", x = TRUE, y = TRUE,
             model = TRUE, na.action = na.fail)
cs <- summary(cox)
cox_table <- data.frame(term = rownames(cs$coefficients),
  comparison = c("Age: per additional year", "Female versus Male",
                 "ECOG score: per additional point"),
  coefficient = cs$coefficients[, "coef"],
  standard_error = cs$coefficients[, "se(coef)"],
  hazard_ratio = cs$conf.int[, "exp(coef)"],
  lower_95 = cs$conf.int[, "lower .95"],
  upper_95 = cs$conf.int[, "upper .95"],
  z = cs$coefficients[, "z"], p_value = cs$coefficients[, "Pr(>|z|)"],
  row.names = NULL)
write_csv(cox_table, "cox_regression.csv")

# 4. PH score tests and scaled Schoenfeld residuals, including global test.
zph <- cox.zph(cox, transform = "km", terms = TRUE, global = TRUE)
ph_table <- data.frame(term = rownames(zph$table),
  chi_square = zph$table[, "chisq"], df = zph$table[, "df"],
  p_value = zph$table[, "p"], row.names = NULL)
write_csv(ph_table, "proportional_hazards_tests.csv")
write_csv(data.frame(time_days = zph$time, transformed_time = zph$x,
                    zph$y, check.names = FALSE), "scaled_schoenfeld_residuals.csv")
martingale <- residuals(cox, type = "martingale")
deviance <- residuals(cox, type = "deviance")
dfbetas <- residuals(cox, type = "dfbetas")
colnames(dfbetas) <- names(coef(cox))
write_csv(data.frame(source_row = which(keep), linear_predictor = cox$linear.predictors,
  martingale = martingale, deviance = deviance, dfbetas, check.names = FALSE),
  "individual_diagnostics.csv")

# Output each plot as a high-resolution PNG and a vector PDF.
palette <- c("#176B9B", "#B34835")
draw_plot <- function(name, draw, width = 10, height = 7) {
  for (ext in c("png", "pdf")) {
    path <- file.path(out_dir, paste0(name, ".", ext))
    if (ext == "png") png(path, width = width, height = height,
                           units = "in", res = 160, bg = "white")
    else pdf(path, width = width, height = height, useDingbats = FALSE)
    tryCatch(draw(), finally = dev.off())
  }
}
draw_km <- function() {
  layout(matrix(1:2, ncol = 1), heights = c(4.4, 1))
  par(mar = c(3.8, 5.2, 3.8, 1.5), las = 1)
  plot(km, col = palette, lty = 1:2, lwd = 2, conf.int = TRUE,
       mark.time = TRUE, pch = 3, cex = 0.6, xlim = c(0, max(clean$time)),
       ylim = c(0, 1), xaxs = "i", xlab = "Follow-up time (days)",
       ylab = "Survival probability", main = "Kaplan-Meier survival by sex")
  legend("topright", legend = levels(clean$sex), col = palette,
         lty = 1:2, lwd = 2, bty = "n")
  mtext(sprintf("Log-rank: chi-square = %.3f (df = %d), p = %s | 95%% pointwise CIs; + = censored",
        logrank_table$chi_square, logrank_df, fmt_p(logrank_table$p_value)),
        side = 3, line = 0.45, cex = 0.8)
  par(mar = c(2.5, 5.2, 1.2, 1.5))
  plot(NA, xlim = c(0, max(clean$time)), ylim = c(0.5, 2.5),
       xaxs = "i", axes = FALSE, xlab = "", ylab = "")
  axis(1, at = risk_times, cex.axis = 0.85)
  axis(2, at = c(2, 1), labels = levels(clean$sex), tick = FALSE, las = 1)
  mtext("Number at risk immediately before each time", side = 3, line = 0.1,
        adj = 0, cex = 0.85)
  for (i in seq_along(levels(clean$sex))) {
    rr <- risk_table[risk_table$group == levels(clean$sex)[i], ]
    text(rr$time_days, 3 - i, rr$n_risk, col = palette[i], cex = 0.9, xpd = NA)
  }
}
draw_forest <- function() {
  layout(matrix(1:3, nrow = 1), widths = c(3.4, 3, 4.3))
  yy <- 3:1
  par(mar = c(4.5, 0.5, 4, 0.2))
  plot.new(); plot.window(xlim = c(0, 1), ylim = c(0.4, 3.8))
  text(0, 3.65, "Predictor", adj = 0, font = 2)
  text(0, yy, c("Age (per year)", "Female vs Male", "ECOG score (per point)"), adj = 0)
  par(mar = c(4.5, 0.2, 4, 0.2))
  plot(NA, xlim = c(0.4, 2.5), ylim = c(0.4, 3.8), log = "x",
       xlab = "Adjusted hazard ratio (log scale)", ylab = "", axes = FALSE)
  axis(1, at = c(0.5, 0.75, 1, 1.5, 2, 2.5),
       labels = c("0.5", "0.75", "1", "1.5", "2", "2.5"), cex.axis = 0.85)
  abline(v = 1, lty = 2, col = "grey55")
  segments(cox_table$lower_95, yy, cox_table$upper_95, yy, lwd = 2, col = palette[1])
  points(cox_table$hazard_ratio, yy, pch = 15, cex = 1.2, col = palette[1])
  title(main = "Adjusted Cox regression", cex.main = 1.1)
  par(mar = c(4.5, 0.2, 4, 0.6))
  plot.new(); plot.window(xlim = c(0, 1), ylim = c(0.4, 3.8))
  text(0.02, 3.65, "HR (95% CI)", adj = 0, font = 2)
  text(0.88, 3.65, "p", adj = 0.5, font = 2)
  text(0.02, yy, sprintf("%.3f (%.3f - %.3f)", cox_table$hazard_ratio,
                        cox_table$lower_95, cox_table$upper_95), adj = 0)
  text(0.88, yy, fmt_p(cox_table$p_value), adj = 0.5)
}
draw_schoenfeld <- function() {
  par(mfrow = c(1, 3), mar = c(5, 4.4, 3.3, 1), oma = c(1, 0, 2, 0))
  for (i in seq_len(ncol(zph$y))) {
    plot(zph, var = i, resid = TRUE, se = TRUE, pch = 16, cex = 0.45,
         col = c(palette[1], "grey50"), lwd = 1.8,
         xlab = "Days (KM-transformed spacing)", ylab = "Estimated coefficient over time")
    abline(h = coef(cox)[i], lty = 3, col = palette[2])
    title(main = sprintf("%s: PH p = %s", ph_table$term[i], fmt_p(ph_table$p_value[i])),
          cex.main = 0.95)
  }
  mtext("Scaled Schoenfeld residuals with smooth fits and +/- 2 SE bands",
        outer = TRUE, side = 3, line = 0.4, font = 2)
  mtext("A roughly horizontal coefficient supports PH; dotted red = fitted constant coefficient.",
        outer = TRUE, side = 1, line = -0.1, cex = 0.8)
}
draw_residuals <- function() {
  set.seed(20261020)
  par(mfrow = c(2, 2), mar = c(4.2, 4.4, 3, 1), oma = c(0, 0, 1, 0))
  plot(cox$linear.predictors, deviance, pch = 16, col = "#176B9B88",
       xlab = "Fitted log relative hazard", ylab = "Deviance residual",
       main = "Residual pattern / unusual outcomes")
  abline(h = 0, col = "grey55", lty = 2)
  lines(lowess(cox$linear.predictors, deviance), col = palette[2], lwd = 2)
  # Omit age so its martingale residual pattern can inform age functional form.
  no_age <- coxph(Surv(time, status) ~ sex + ph.ecog, data = clean, ties = "efron")
  age_resid <- residuals(no_age, type = "martingale")
  plot(clean$age, age_resid, pch = 16, col = "#176B9B88", xlab = "Age (years)",
       ylab = "Martingale residual (model excluding age)", main = "Exploratory age functional form")
  abline(h = 0, col = "grey55", lty = 2)
  lines(lowess(clean$age, age_resid), col = palette[2], lwd = 2)
  plot(jitter(clean$ph.ecog, amount = 0.08), martingale, pch = 16,
       col = "#176B9B88", xlab = "ECOG score (jittered for visibility)",
       ylab = "Martingale residual", main = "ECOG residual distribution", xaxt = "n")
  axis(1, at = sort(unique(clean$ph.ecog)))
  abline(h = 0, col = "grey55", lty = 2)
  matplot(seq_len(nrow(clean)), dfbetas, type = "h", lty = 1,
          col = c(palette, "#507A43"), xlab = "Cleaned observation index",
          ylab = "Standardized coefficient change (dfbetas)",
          main = "Influence on each fitted coefficient")
  abline(h = c(-1, 1) * 2 / sqrt(nrow(clean)), lty = 2, col = "grey55")
  legend("topright", legend = colnames(dfbetas), col = c(palette, "#507A43"),
         lty = 1, bty = "n", cex = 0.8)
}
set.seed(20261020) # Only the visual jitter in the residual plots is stochastic.
draw_plot("kaplan_meier_by_sex", draw_km)
draw_plot("cox_forest", draw_forest, width = 12, height = 5)
draw_plot("schoenfeld_diagnostics", draw_schoenfeld, width = 15, height = 5.5)
draw_plot("residual_influence_diagnostics", draw_residuals, width = 12, height = 9)

# Persist full numerical output, model objects and exact runtime information.
saveRDS(list(km = km, logrank = logrank, cox = cox, cox_zph = zph),
        file.path(out_dir, "fitted_models.rds"))
capture.output(sessionInfo(), file = file.path(out_dir, "session_info.txt"))
capture.output({
  cat("DATA CLEANING\n"); print(flow, row.names = FALSE)
  cat("\nCLEANED DATA SUMMARY\n"); print(summary(clean)); print(descriptive, row.names = FALSE)
  cat("\nECOG COUNTS BY SEX\n"); print(ecog_counts, row.names = FALSE)
  cat("\nKAPLAN-MEIER MEDIANS (DAYS)\n"); print(km_medians, row.names = FALSE)
  cat("\nTWO-SIDED LOG-RANK TEST\n"); print(logrank_table, row.names = FALSE)
  cat("\nMULTIVARIABLE COX MODEL\n"); print(cs)
  cat("\nCOEFFICIENTS AND HAZARD RATIOS\n"); print(cox_table, row.names = FALSE)
  cat("\nPROPORTIONAL HAZARDS SCORE TESTS (KM TIME TRANSFORM)\n"); print(zph)
}, file = file.path(out_dir, "analysis_summary.txt"))

# A portable HTML report with relative links to all generated figures and CSVs.
escape_html <- function(x) {
  x <- gsub("&", "&amp;", as.character(x), fixed = TRUE)
  x <- gsub("<", "&lt;", x, fixed = TRUE)
  gsub(">", "&gt;", x, fixed = TRUE)
}
html_table <- function(x, digits = 4) {
  if ("p_value" %in% names(x)) x$p_value <- fmt_p(x$p_value)
  x[] <- lapply(x, function(v) if (is.numeric(v)) format(round(v, digits), trim = TRUE) else v)
  paste0("<table><thead><tr>", paste0("<th>", escape_html(names(x)), "</th>", collapse = ""),
    "</tr></thead><tbody>", paste(apply(x, 1, function(r) paste0("<tr>",
    paste0("<td>", escape_html(r), "</td>", collapse = ""), "</tr>")), collapse = ""),
    "</tbody></table>")
}
figure <- function(stem, caption) paste0("<figure><img src='", stem,
  ".png' alt='", caption, "'><figcaption>", caption,
  " <a href='", stem, ".pdf'>Vector PDF</a></figcaption></figure>")
global_p <- ph_table$p_value[ph_table$term == "GLOBAL"]
ph_interpretation <- if (global_p < 0.05) {
  "The global PH test detects evidence of nonproportional hazards at the 0.05 level; interpret constant hazard ratios cautiously and consider a time-varying or stratified model."
} else {
  "The global PH test does not detect evidence of nonproportional hazards at the 0.05 level. This does not prove proportional hazards; inspect each residual curve and its uncertainty."
}
ecog_bad <- ph_table$p_value[ph_table$term != "GLOBAL"] < 0.05
term_note <- if (any(ecog_bad)) paste0(" Significant individual PH tests: ",
  paste(ph_table$term[ph_table$term != "GLOBAL"][ecog_bad], collapse = ", "), ".") else
  " No individual PH test has p < 0.05."
links <- list.files(out_dir, pattern = "\\.(csv|txt|rds)$")
report <- c(
  "<!doctype html><html lang='en'><head><meta charset='utf-8'>",
  "<meta name='viewport' content='width=device-width,initial-scale=1'><title>Lung survival analysis</title>",
  "<style>body{font:16px/1.55 system-ui,sans-serif;color:#183142;max-width:1150px;margin:36px auto;padding:0 22px}h1,h2{line-height:1.2}h2{margin-top:2em}table{border-collapse:collapse;font-size:14px;display:block;overflow-x:auto}th,td{padding:8px 12px;border-bottom:1px solid #d7e0e5;text-align:left;white-space:nowrap}th{background:#edf4f7}img{max-width:100%;height:auto}figure{margin:28px 0}figcaption{color:#526675;font-size:14px}code{background:#edf4f7;padding:2px 5px}a{color:#176b9b}</style></head><body>",
  "<h1>Survival analysis of the NCCTG lung dataset</h1>",
  sprintf("<p>Complete-case analysis: <strong>%d patients, %d deaths, %d censored observations</strong>. All analyses use this same sample.</p>", nrow(clean), sum(clean$status), sum(clean$status == 0)),
  "<h2>Data loading and preprocessing</h2>",
  "<p>Loaded <code>survival::lung</code> and retained time, status, age, sex, and ph.ecog. Removed missing required values and rejected nonfinite values, nonpositive survival times, status codes outside {1,2}, and sex codes outside {1,2}. Original status 2 becomes death=1; original status 1 becomes censored=0. The cleaned status column stores this binary indicator. Sex is a factor with Male as reference and Female as the other level. Time is measured in days; age in years.</p>",
  html_table(flow), html_table(descriptive),
  "<p>The follow-up median above is the median observed time to death or censoring, not the Kaplan-Meier median survival or a reverse Kaplan-Meier estimate of potential follow-up.</p>",
  "<h3>ECOG distribution</h3>", html_table(ecog_counts),
  "<h2>Kaplan-Meier estimation and log-rank comparison</h2>",
  "<p>Unadjusted sex-specific Kaplan-Meier curves use 95% log-log pointwise confidence intervals. Censoring marks and a risk table are included. The two-sided log-rank test uses rho=0 and its chi-square upper-tail p-value.</p>",
  html_table(logrank_table), html_table(km_medians),
  figure("kaplan_meier_by_sex", "Unadjusted Kaplan-Meier curves by sex, confidence intervals, and numbers at risk."),
  "<h2>Multivariable Cox proportional hazards regression</h2>",
  "<p>Model: <code>Surv(time, status) ~ age + sex + ph.ecog</code>, with Efron handling of tied deaths. All coefficients and hazard ratios are adjusted for the other included predictors. Age is modeled per year, Female is compared with Male, and ECOG is modeled as a numeric score per point. The latter assumes equal log-hazard increments across score levels. Confidence intervals and two-sided p-values are Wald based.</p>",
  html_table(cox_table),
  sprintf("<p>Female versus Male: adjusted HR %.3f (95%% CI %.3f to %.3f), p=%s. Each additional ECOG point: adjusted HR %.3f (95%% CI %.3f to %.3f), p=%s. These are associations and do not establish causal effects.</p>",
          cox_table$hazard_ratio[2], cox_table$lower_95[2], cox_table$upper_95[2], fmt_p(cox_table$p_value[2]),
          cox_table$hazard_ratio[3], cox_table$lower_95[3], cox_table$upper_95[3], fmt_p(cox_table$p_value[3])),
  figure("cox_forest", "Adjusted hazard ratios and 95% confidence intervals; reference line HR=1."),
  "<h2>Model diagnostics</h2>",
  "<p>Proportional hazards are assessed using <code>cox.zph</code> score tests with the Kaplan-Meier time transformation, including term-specific and global tests.</p>",
  html_table(ph_table), paste0("<p>", ph_interpretation, term_note, "</p>"),
  figure("schoenfeld_diagnostics", "Scaled Schoenfeld residuals, smooth time-dependent coefficients, and approximate two-standard-error bands."),
  "<p>The dotted red lines mark fitted constant coefficients, not a null effect of zero. Systematic time trends suggest departures from PH. The global test has no separate residual curve.</p>",
  "<p>Visual inspection shows curvature in the smoothed age and ECOG coefficients and an upward trend in the sex coefficient. The nonsignificant score tests do not exclude nonlinear time variation. These graphical patterns merit sensitivity analysis with flexible time-dependent effects if this model is used for substantive inference.</p>",
  figure("residual_influence_diagnostics", "Exploratory residual patterns, age functional form, ECOG residuals, and coefficient influence."),
  "<p>The age panel uses martingale residuals from a model excluding age. Its smoother is an exploratory functional-form check. The ECOG panel describes residuals across score values; it is not a formal test of the numeric ECOG assumption. Influence guide lines are +/-2/sqrt(n), an exploratory screening rule. Flagged observations are not automatically removed. The plotted jitter affects display only.</p>",
  "<p>Inference assumes independent observations and noninformative censoring (conditional on the modeled covariates). These assumptions cannot be established by Schoenfeld residuals. Complete-case exclusion may introduce selection bias. Linear age and ECOG effects also require consideration beyond PH tests; no data-driven model selection was performed.</p>",
  "<h2>Reproducibility and downloads</h2>",
  sprintf("<p>Executed with %s and survival %s. Rerun <code>Rscript --vanilla survival_workflow.R</code>, optionally followed by an output directory. No external data downloads or plotting packages are needed. Numerical CSVs retain full output precision; report tables are rounded.</p>", escape_html(R.version.string), packageVersion("survival")),
  paste0("<ul>", paste0("<li><a href='", links, "'>", links, "</a></li>", collapse = ""), "</ul>"),
  "<h2>Method and dataset references</h2><ul>",
  "<li><a href='https://stat.ethz.ch/R-manual/R-devel/library/survival/html/lung.html'>survival documentation: lung dataset and coding</a></li>",
  "<li><a href='https://www.stat.ethz.ch/R-manual/R-devel/library/survival/html/survdiff.html'>survdiff: log-rank test</a></li>",
  "<li><a href='https://stat.ethz.ch/R-manual/R-devel/library/survival/html/cox.zph.html'>cox.zph: proportional hazards tests</a></li>",
  "<li><a href='https://www.stat.ethz.ch/R-manual/R-devel/library/survival/html/plot.cox.zph.html'>Schoenfeld diagnostic plotting</a></li></ul></body></html>"
)
writeLines(report, file.path(out_dir, "survival_report.html"), useBytes = TRUE)

# Verify internally consistent sample sizes, event totals, estimates, and exports.
stopifnot(sum(km$n) == nrow(clean), cox$n == nrow(clean),
          cox$nevent == sum(clean$status),
          all(descriptive$n == descriptive$events + descriptive$censored),
          all(is.finite(cox_table$coefficient)),
          all(cox_table$lower_95 <= cox_table$hazard_ratio),
          all(cox_table$upper_95 >= cox_table$hazard_ratio),
          nrow(ph_table) == 4L, tail(ph_table$term, 1) == "GLOBAL",
          all(ph_table$p_value >= 0 & ph_table$p_value <= 1))
plot_paths <- file.path(out_dir, as.vector(outer(
  c("kaplan_meier_by_sex", "cox_forest", "schoenfeld_diagnostics",
    "residual_influence_diagnostics"), c("png", "pdf"), paste, sep = ".")))
stopifnot(all(file.exists(plot_paths)), all(file.info(plot_paths)$size > 1000))
cat(readLines(file.path(out_dir, "analysis_summary.txt")), sep = "\n")
cat("\n\nAll workflow checks passed. Report:", file.path(out_dir, "survival_report.html"), "\n")
