#!/usr/bin/env Rscript
# End-to-end analysis of survival::lung. Only the recommended survival package
# and base R are required. Run: Rscript --vanilla survival_analysis.R [output_dir]

options(warn = 1, contrasts = c("contr.treatment", "contr.poly"))
if (!requireNamespace("survival", quietly = TRUE)) {
  stop("The survival package is required. Install it with install.packages('survival').")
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
out <- function(name) file.path(out_dir, name)
save_csv <- function(x, name) write.csv(x, out(name), row.names = FALSE, na = "")

# 1. Load and clean before constructing a survival response. Filtering 1/2 codes
# BEFORE recoding avoids the Surv() convention that can infer event coding.
raw <- survival::lung[, c("time", "status", "age", "sex", "ph.ecog")]
missing_by_variable <- data.frame(variable = names(raw),
                                  missing = colSums(is.na(raw)))
complete <- complete.cases(raw)
candidate <- raw[complete, , drop = FALSE]
valid <- is.finite(candidate$time) & candidate$time > 0 &
  candidate$status %in% c(1, 2) & candidate$sex %in% c(1, 2)
clean <- candidate[valid, , drop = FALSE]
source_rows <- which(complete)[valid]
clean$status <- as.integer(clean$status == 2)
clean$sex <- factor(clean$sex, levels = c(1, 2), labels = c("Male", "Female"))
rownames(clean) <- NULL
stopifnot(nrow(clean) > 0L, all(is.finite(clean$age)),
          all(is.finite(clean$ph.ecog)), all(clean$time > 0),
          all(clean$status %in% 0:1), all(table(clean$sex) > 0),
          sum(clean$status) > 0)

cleaning_audit <- data.frame(
  step = c("Original rows", "Removed: missing selected variables",
           "Removed: invalid time/status/sex after missing-value removal", "Retained rows"),
  n = c(nrow(raw), sum(!complete), sum(!valid), nrow(clean)))
overall <- data.frame(n = nrow(clean), events = sum(clean$status),
                      censored = sum(clean$status == 0),
                      age_mean = mean(clean$age), age_sd = sd(clean$age),
                      time_min_days = min(clean$time), time_max_days = max(clean$time))
by_sex <- do.call(rbind, lapply(levels(clean$sex), function(group) {
  d <- clean[clean$sex == group, ]
  data.frame(sex = group, n = nrow(d), events = sum(d$status),
             censored = sum(d$status == 0), age_mean = mean(d$age), age_sd = sd(d$age))
}))
ecog_counts <- as.data.frame(table(sex = clean$sex, ph.ecog = clean$ph.ecog))
save_csv(clean, "cleaned_lung.csv")
save_csv(data.frame(analysis_row = seq_len(nrow(clean)), source_row = source_rows),
         "row_mapping.csv")
save_csv(cleaning_audit, "cleaning_audit.csv")
save_csv(missing_by_variable, "missing_by_variable.csv")
save_csv(overall, "overall_summary.csv")
save_csv(by_sex, "summary_by_sex.csv")
save_csv(ecog_counts, "ecog_counts_by_sex.csv")

# 2. Kaplan-Meier estimates and the ordinary two-sided log-rank test (rho = 0).
km <- survfit(Surv(time, status) ~ sex, data = clean,
              conf.int = 0.95, conf.type = "log-log", na.action = na.fail)
logrank <- survdiff(Surv(time, status) ~ sex, data = clean,
                    rho = 0, na.action = na.fail)
logrank_df <- length(logrank$n) - 1L
logrank_p <- pchisq(logrank$chisq, df = logrank_df, lower.tail = FALSE)
logrank_table <- data.frame(test = "Two-sided log-rank", chisq = logrank$chisq,
                            df = logrank_df, p_value = logrank_p)
logrank_groups <- data.frame(sex = sub("^sex=", "", names(logrank$n)),
                             n = as.numeric(logrank$n), observed = as.numeric(logrank$obs),
                             expected = as.numeric(logrank$exp))
km_tab <- as.data.frame(summary(km)$table)
km_medians <- data.frame(sex = sub("^sex=", "", rownames(km_tab)),
                         median_days = km_tab$median, lower_95_days = km_tab$`0.95LCL`,
                         upper_95_days = km_tab$`0.95UCL`, row.names = NULL)
ks <- summary(km, censored = TRUE)
km_steps <- data.frame(sex = sub("^sex=", "", as.character(ks$strata)),
                       time_days = ks$time, n_risk = ks$n.risk, n_event = ks$n.event,
                       n_censor = ks$n.censor, survival = ks$surv,
                       lower_95 = ks$lower, upper_95 = ks$upper)
risk_times <- seq(0, ceiling(max(clean$time) / 200) * 200, by = 200)
risk_table <- do.call(rbind, lapply(levels(clean$sex), function(group) {
  data.frame(sex = group, time_days = risk_times,
             n_risk = vapply(risk_times, function(t) {
               sum(clean$sex == group & clean$time >= t)
             }, integer(1)))
}))
save_csv(logrank_table, "logrank_test.csv")
save_csv(logrank_groups, "logrank_group_counts.csv")
save_csv(km_medians, "km_median_survival.csv")
save_csv(km_steps, "km_survival_estimates.csv")
save_csv(risk_table, "numbers_at_risk.csv")

# 3. Multivariable Cox model: age in years, Female vs Male, ECOG per point.
# Efron's approximation handles tied event times; retain x/y for diagnostics.
cox <- coxph(Surv(time, status) ~ age + sex + ph.ecog, data = clean,
             ties = "efron", x = TRUE, y = TRUE, model = TRUE, na.action = na.fail)
cs <- summary(cox, conf.int = 0.95)
labels <- c("Age (per year)", "Female vs Male", "ECOG score (per point)")
cox_table <- data.frame(
  term = rownames(cs$coefficients), comparison = labels,
  coefficient = cs$coefficients[, "coef"],
  standard_error = cs$coefficients[, "se(coef)"],
  hazard_ratio = cs$conf.int[, "exp(coef)"],
  lower_95 = cs$conf.int[, "lower .95"], upper_95 = cs$conf.int[, "upper .95"],
  z = cs$coefficients[, "z"], p_value = cs$coefficients[, "Pr(>|z|)"],
  row.names = NULL)
save_csv(cox_table, "cox_results.csv")

# 4. Schoenfeld score tests, including the global test. A KM time transform
# matches the documented cox.zph default. Plot each estimated beta(t).
ph <- cox.zph(cox, transform = "km", terms = TRUE, global = TRUE)
ph_table <- data.frame(term = rownames(ph$table), chisq = ph$table[, "chisq"],
                       df = ph$table[, "df"], p_value = ph$table[, "p"], row.names = NULL)
save_csv(ph_table, "proportional_hazards_tests.csv")
save_csv(data.frame(time_days = ph$time, transformed_time = ph$x, ph$y,
                    check.names = FALSE), "scaled_schoenfeld_residuals.csv")
martingale <- residuals(cox, type = "martingale")
deviance <- residuals(cox, type = "deviance")
dfbetas <- residuals(cox, type = "dfbetas")
residual_table <- data.frame(analysis_row = seq_len(nrow(clean)), source_row = source_rows,
                             linear_predictor = cox$linear.predictors,
                             martingale = martingale, deviance = deviance,
                             dfbetas, check.names = FALSE)
names(residual_table)[6:8] <- paste0("dfbetas_", names(coef(cox)))
save_csv(residual_table, "model_residuals.csv")

# Produce the same standalone figure in raster and vector formats.
colours <- c("#2563A6", "#BD4C35")
ink <- "#243447"
draw_both <- function(stem, width, height, fun) {
  render <- function(extension) {
    if (extension == "png") {
      png(out(paste0(stem, ".png")), width = width, height = height,
          units = "in", res = 180, bg = "white")
    } else pdf(out(paste0(stem, ".pdf")), width = width, height = height,
               useDingbats = FALSE)
    on.exit(dev.off())
    par(family = "sans", col = ink, col.axis = ink, col.lab = ink,
        fg = ink, las = 1, bty = "l")
    fun()
  }
  render("png")
  render("pdf")
}
pretty_p <- function(p) format.pval(p, digits = 4, eps = 0.0001)
draw_km <- function() {
  layout(matrix(c(1, 2), ncol = 1), heights = c(4.3, 1.3))
  par(mar = c(5.0, 4.6, 3.8, 1.4))
  plot(km, col = colours, lwd = 2.3, lty = 1, conf.int = TRUE,
       mark.time = TRUE, pch = 3, cex = 0.55,
       xlim = range(risk_times), ylim = c(0, 1), xaxt = "n",
       xlab = "Follow-up (days)", ylab = "Survival probability",
       main = "Kaplan-Meier survival by sex")
  axis(1, at = risk_times)
  legend("topright", legend = levels(clean$sex), col = colours, lwd = 2.3,
         bty = "n", cex = 0.95)
  mtext(sprintf("Log-rank: chi-square = %.3f, df = %d, p = %s",
                logrank$chisq, logrank_df, pretty_p(logrank_p)),
        side = 3, line = 0.4, cex = 0.86)
  par(mar = c(2.4, 4.6, 1.1, 1.4))
  plot(NA, xlim = range(risk_times), ylim = c(0.5, 2.5),
       xlab = "", ylab = "", axes = FALSE)
  mtext("Number at risk", side = 3, adj = 0, line = 0, cex = 0.9)
  for (i in 1:2) {
    y <- 3 - i
    axis(2, at = y, labels = levels(clean$sex)[i], tick = FALSE,
         col.axis = colours[i], cex.axis = 0.9)
    text(risk_times, rep(y, length(risk_times)),
         risk_table$n_risk[risk_table$sex == levels(clean$sex)[i]],
         col = colours[i], cex = 0.9)
  }
  mtext("Dashed lines: pointwise 95% confidence intervals; + marks: censored observations.",
        side = 1, line = 1.1, cex = 0.76)
}
draw_forest <- function() {
  layout(matrix(c(1, 2), nrow = 1), widths = c(3.5, 1.8))
  par(mar = c(4.6, 10.7, 4.8, 0.8))
  y <- rev(seq_len(nrow(cox_table)))
  plot(NA, xlim = c(0.35, 2.6), ylim = c(0.4, 3.9), log = "x",
       yaxt = "n", xaxt = "n", xlab = "Adjusted hazard ratio (log scale)", ylab = "")
  axis(1, at = c(0.4, 0.5, 0.75, 1, 1.5, 2, 2.5),
       labels = c("0.4", "0.5", "0.75", "1", "1.5", "2", "2.5"))
  axis(2, at = y, labels = labels, tick = FALSE, cex.axis = 0.95)
  abline(v = 1, lty = 2, col = "#8796A5")
  segments(cox_table$lower_95, y, cox_table$upper_95, y, lwd = 2.5, col = colours[1])
  points(cox_table$hazard_ratio, y, pch = 15, cex = 1.2, col = colours[1])
  segments(cox_table$lower_95, y - 0.07, cox_table$lower_95, y + 0.07, col = colours[1])
  segments(cox_table$upper_95, y - 0.07, cox_table$upper_95, y + 0.07, col = colours[1])
  title("Cox proportional hazards model", adj = 0, line = 2.6)
  mtext(sprintf("n = %d; deaths = %d; Efron ties; Male reference",
                nrow(clean), sum(clean$status)), side = 3, line = 1, adj = 0, cex = 0.8)
  par(mar = c(4.6, 0, 4.8, 0.5))
  plot.new()
  plot.window(xlim = c(0, 1), ylim = c(0.4, 3.9))
  text(0.01, 3.75, "HR (95% CI)", adj = 0, font = 2, cex = 0.85)
  text(0.99, 3.75, "p-value", adj = 1, font = 2, cex = 0.85)
  text(0.01, y, sprintf("%.3f (%.3f-%.3f)", cox_table$hazard_ratio,
                        cox_table$lower_95, cox_table$upper_95), adj = 0, cex = 0.83)
  text(0.99, y, vapply(cox_table$p_value, pretty_p, character(1)), adj = 1, cex = 0.83)
}
draw_ph <- function() {
  par(mfrow = c(1, 3), mar = c(4.7, 4.5, 3.1, 1), oma = c(2.1, 0, 3.1, 0))
  for (i in seq_along(coef(cox))) {
    plot(ph, var = i, resid = TRUE, se = TRUE, df = 4,
         xlab = "Follow-up (days; KM-transformed axis)",
         ylab = "Estimated coefficient over time", col = "#8093A5", pch = 16, cex = 0.45,
         main = sprintf("%s\nPH test p = %s", labels[i], pretty_p(ph_table$p_value[i])))
    abline(h = coef(cox)[i], col = colours[2], lty = 2, lwd = 1.8)
  }
  mtext("Schoenfeld residual diagnostics", outer = TRUE, side = 3, line = 1, font = 2, cex = 1.2)
  mtext(sprintf("Global PH test: chi-square = %.3f, df = %d, p = %s",
                ph_table$chisq[4], ph_table$df[4], pretty_p(ph_table$p_value[4])),
        outer = TRUE, side = 3, line = -0.35, cex = 0.9)
  mtext("Solid: smooth beta(t); dotted: approximate +/-2 SE; red dashed: constant fitted coefficient.",
        outer = TRUE, side = 1, line = 0.5, cex = 0.82)
}
draw_residuals <- function() {
  par(mfrow = c(2, 2), mar = c(4.2, 4.6, 3, 1), oma = c(1.4, 0, 2.4, 0))
  plot(clean$age, martingale, pch = 16, cex = 0.65, col = "#748DA6",
       xlab = "Age (years)", ylab = "Martingale residual", main = "Residual pattern by age")
  abline(h = 0, lty = 2, col = "#98A4B0")
  lines(lowess(clean$age, martingale), col = colours[2], lwd = 2)
  boxplot(martingale ~ factor(clean$ph.ecog), col = "#DBE6F1", border = "#748DA6",
          xlab = "ECOG performance score", ylab = "Martingale residual",
          main = "Residual pattern by ECOG")
  abline(h = 0, lty = 2, col = "#98A4B0")
  plot(cox$linear.predictors, deviance, pch = 16, cex = 0.65, col = "#748DA6",
       ylim = extendrange(deviance, f = 0.10),
       xlab = "Cox linear predictor", ylab = "Deviance residual",
       main = "Potentially unusual observations")
  abline(h = 0, lty = 2, col = "#98A4B0")
  extreme <- order(abs(deviance), decreasing = TRUE)[1:3]
  text(cox$linear.predictors[extreme], deviance[extreme], labels = source_rows[extreme],
       pos = 3, cex = 0.75, col = colours[2])
  matplot(seq_len(nrow(clean)), dfbetas, type = "p", pch = c(16, 17, 15), cex = 0.65,
          col = c(colours, "#39765A"), xlab = "Analysis row", ylab = "Standardized DFBETA",
          main = "Influence on coefficient estimates")
  abline(h = c(-1, 1) * 2 / sqrt(nrow(clean)), lty = 2, col = "#98A4B0")
  legend("topright", legend = c("Age", "Female", "ECOG"),
         col = c(colours, "#39765A"), pch = c(16, 17, 15), bty = "n", cex = 0.72)
  mtext("Additional Cox model diagnostics", outer = TRUE, side = 3, line = 0.6, font = 2, cex = 1.2)
  mtext("Deviance labels refer to original dataset rows. DFBETA guides: +/-2/sqrt(n), for screening only.",
        outer = TRUE, side = 1, line = 0.15, cex = 0.8)
}
draw_both("kaplan_meier_by_sex", 9, 7.3, draw_km)
draw_both("cox_forest_plot", 11, 4.5, draw_forest)
draw_both("schoenfeld_diagnostics", 13, 5.2, draw_ph)
draw_both("residual_diagnostics", 10, 8.3, draw_residuals)

# Meaningful integrity checks: preserve event mapping, independently recover
# the two-group log-rank statistic, verify HR/CI arithmetic and survival bounds.
check <- function(condition, description) {
  if (!isTRUE(condition)) stop("Validation failed: ", description)
  data.frame(check = description, result = "PASS")
}
checks <- rbind(
  check(nrow(raw) == sum(!complete) + sum(!valid) + nrow(clean), "Cleaning counts reconcile"),
  check(identical(clean$status, as.integer(raw$status[source_rows] == 2)), "Death/censor mapping matches source"),
  check(sum(by_sex$n) == nrow(clean) && sum(by_sex$events) == sum(clean$status), "Group totals reconcile"),
  check(cox$n == nrow(clean) && cox$nevent == sum(clean$status), "Cox uses all cleaned observations"),
  check(isTRUE(all.equal(as.numeric(logrank$chisq),
                         as.numeric((logrank$obs[1] - logrank$exp[1])^2 / logrank$var[1, 1]))),
        "Log-rank statistic independently recovered from observed/expected events"),
  check(max(abs(cox_table$hazard_ratio - exp(cox_table$coefficient))) < 1e-12,
        "Hazard ratios equal exp(coefficients)"),
  check(max(abs(cox_table$lower_95 - exp(cox_table$coefficient - qnorm(0.975) * cox_table$standard_error))) < 1e-10 &&
          max(abs(cox_table$upper_95 - exp(cox_table$coefficient + qnorm(0.975) * cox_table$standard_error))) < 1e-10,
        "Wald confidence intervals independently recovered"),
  check(all(km_steps$survival >= 0 & km_steps$survival <= 1) &&
          all(vapply(split(km_steps$survival, km_steps$sex), function(s) all(diff(s) <= 1e-12), logical(1))),
        "KM estimates bounded and nonincreasing"),
  check("GLOBAL" %in% ph_table$term && all(ph_table$p_value >= 0 & ph_table$p_value <= 1),
        "PH tests include valid global and term p-values")
)
save_csv(checks, "validation_checks.csv")
saveRDS(list(data = clean, source_rows = source_rows, km = km, logrank = logrank,
             cox = cox, ph = ph, checks = checks), out("analysis_objects.rds"))
writeLines(capture.output(sessionInfo()), out("session_info.txt"))

# A self-contained text summary plus an HTML report linking the saved figures.
summary_text <- capture.output({
  cat("SURVIVAL ANALYSIS: survival::lung\n\n")
  print(cleaning_audit, row.names = FALSE)
  cat("\nOverall summary:\n"); print(overall, row.names = FALSE)
  cat("\nSummary by sex:\n"); print(by_sex, row.names = FALSE)
  cat("\nCleaned data summary:\n"); print(summary(clean))
  cat("\nKM median survival (95% CI, days):\n"); print(km_medians, row.names = FALSE)
  cat("\nTwo-sided log-rank test:\n"); print(logrank_table, row.names = FALSE, digits = 7)
  cat("\nCox model (age per year; Female vs Male; ECOG per point):\n")
  print(cox_table, row.names = FALSE, digits = 7)
  cat("\nSchoenfeld proportional hazards tests (KM time transform):\n")
  print(ph_table, row.names = FALSE, digits = 7)
  cat("\nValidation:\n"); print(checks, row.names = FALSE)
})
writeLines(summary_text, out("analysis_summary.txt"))
escape <- function(x) {
  x <- gsub("&", "&amp;", as.character(x), fixed = TRUE)
  x <- gsub("<", "&lt;", x, fixed = TRUE)
  gsub(">", "&gt;", x, fixed = TRUE)
}
html_table <- function(d) {
  headers <- paste0("<th>", escape(names(d)), "</th>", collapse = "")
  rows <- vapply(seq_len(nrow(d)), function(i) {
    values <- vapply(d, function(col) {
      value <- col[i]
      if (is.numeric(value)) {
        if (is.na(value)) return("Not estimable")
        if (is.infinite(value)) return("Infinity")
        if (value == round(value)) return(format(value, scientific = FALSE, trim = TRUE))
        return(formatC(value, digits = 4, format = "g"))
      }
      as.character(value)
    }, character(1))
    paste0("<tr>", paste0("<td>", escape(values), "</td>", collapse = ""), "</tr>")
  }, character(1))
  paste0("<div class='table-wrap'><table><thead><tr>", headers,
         "</tr></thead><tbody>", paste(rows, collapse = "\n"), "</tbody></table></div>")
}
figure <- function(stem, caption) paste0(
  "<figure><img src='", stem, ".png' alt='", caption,
  "'><figcaption>", caption, " <a href='", stem, ".pdf'>Vector PDF</a></figcaption></figure>")
global_p <- ph_table$p_value[ph_table$term == "GLOBAL"]
ph_conclusion <- if (global_p < 0.05) {
  "The global test provides evidence of departure from proportional hazards at the 0.05 level. Inspect term tests and plots before interpreting constant hazard ratios."
} else {
  "The global test does not provide evidence of departure from proportional hazards at the 0.05 level. A nonsignificant result does not establish that hazards are proportional."
}
term_flags <- ph_table$term[ph_table$term != "GLOBAL" & ph_table$p_value < 0.05]
term_conclusion <- if (length(term_flags)) {
  paste("Term tests below 0.05:", paste(term_flags, collapse = ", "), ".")
} else "None of the individual term tests has p &lt; 0.05."
html <- c(
  "<!doctype html><html lang='en'><head><meta charset='utf-8'>",
  "<meta name='viewport' content='width=device-width, initial-scale=1'>",
  "<title>Lung cancer survival analysis</title><style>",
  "body{font:16px/1.6 system-ui,sans-serif;color:#243447;background:#f4f7fa;margin:0}",
  "main{max-width:1120px;margin:35px auto;padding:35px;background:white;border-radius:12px}",
  "h1,h2{line-height:1.25}h1{color:#2563a6}h2{margin-top:38px}a{color:#2563a6}",
  ".lead{font-size:19px}.table-wrap{overflow-x:auto}table{border-collapse:collapse;width:100%;font-size:14px}",
  "th,td{padding:9px 12px;border-bottom:1px solid #dbe4ed;text-align:right;white-space:nowrap}",
  "th:first-child,td:first-child{text-align:left}th{background:#eef3f8}figure{margin:25px 0}",
  "img{display:block;width:100%;height:auto}figcaption{font-size:14px;color:#526477}",
  "code{background:#eef3f8;padding:2px 5px} .note{padding:15px 20px;background:#eef3f8;border-left:4px solid #2563a6}",
  "</style></head><body><main><h1>Lung cancer survival analysis</h1>",
  sprintf("<p class='lead'>%d patients; %d deaths; %d censored observations.</p>",
          nrow(clean), sum(clean$status), sum(clean$status == 0)),
  "<p>Source: the NCCTG lung cancer dataset bundled with the R <code>survival</code> package. Survival time is measured in days.</p>",
  "<h2>Data preparation</h2>",
  "<p>Only time, status, age, sex, and ph.ecog were retained. Complete cases were filtered for finite positive survival time, original status codes 1/2, and original sex codes 1/2. Status was then recoded to 1 = death and 0 = censored. Sex has levels Male (reference) and Female. The same cleaned cohort was used throughout.</p>",
  html_table(cleaning_audit), html_table(by_sex),
  "<p>Missingness before cleaning:</p>", html_table(missing_by_variable),
  "<p>ECOG score distribution in the cleaned cohort:</p>", html_table(ecog_counts),
  "<h2>Kaplan-Meier estimates and log-rank comparison</h2>",
  "<p>Curves include pointwise 95% log-log confidence intervals and censor marks. Numbers at risk count patients still under observation immediately before each displayed time. The ordinary log-rank test (rho = 0) tests equality of survival distributions against differences in either direction.</p>",
  html_table(logrank_table), html_table(km_medians),
  figure("kaplan_meier_by_sex", "Kaplan-Meier survival probabilities by sex, with numbers at risk."),
  "<h2>Adjusted Cox proportional hazards model</h2>",
  "<p><code>Surv(time, status) ~ age + sex + ph.ecog</code>, fitted using Efron handling of ties. Age and ECOG are numeric: effects correspond to a one-year and a one-point increase, respectively. Sex compares Female with Male. Coefficient tests and 95% confidence intervals use the Wald method.</p>",
  html_table(cox_table),
  sprintf("<p>Adjusted female-to-male HR = %.3f (95%% CI %.3f to %.3f); ECOG HR per point = %.3f (95%% CI %.3f to %.3f). These are associations conditional on the other predictors.</p>",
          cox_table$hazard_ratio[2], cox_table$lower_95[2], cox_table$upper_95[2],
          cox_table$hazard_ratio[3], cox_table$lower_95[3], cox_table$upper_95[3]),
  figure("cox_forest_plot", "Adjusted hazard ratios with 95% confidence intervals."),
  "<h2>Proportional hazards diagnostics</h2>",
  "<p>Schoenfeld residual score tests use a Kaplan-Meier transformation of follow-up time. Each term is tested for a time-dependent effect, and the global test evaluates all terms jointly.</p>",
  html_table(ph_table), paste0("<p class='note'>", ph_conclusion, " ", term_conclusion, "</p>"),
  figure("schoenfeld_diagnostics", "Estimated time-varying coefficients with approximate uncertainty bands and constant-coefficient reference lines."),
  "<h2>Additional residual and influence diagnostics</h2>",
  figure("residual_diagnostics", "Martingale, deviance, and standardized DFBETA diagnostic plots."),
  "<p>Martingale residual patterns are descriptive screens for covariate specification; deviance residuals highlight unusual observations. DFBETA guides of +/-2/sqrt(n) screen for possible influence and do not justify automatic deletion. The original cohort is retained for all estimates.</p>",
  "<h2>Interpretation and limitations</h2>",
  "<p>Kaplan-Meier and log-rank results are unadjusted. Cox estimates adjust for the listed predictors and assume log-linear age/ECOG effects, proportional hazards, and noninformative censoring conditional on the model. Schoenfeld tests address proportionality, not all these assumptions. Sparse ECOG categories limit functional-form assessment. Complete-case filtering may introduce selection bias; these observational associations do not establish causation.</p>",
  "<h2>Reproducibility and outputs</h2>", html_table(checks),
  sprintf("<p>Executed using %s and survival %s. No random procedures were used.</p>",
          escape(R.version.string), escape(as.character(packageVersion("survival")))),
  "<p>Run <code>Rscript --vanilla survival_analysis.R</code> to regenerate this report and all outputs. An optional first argument specifies a different output directory.</p>",
  "<p><a href='analysis_summary.txt'>Plain-text results</a> &middot; <a href='cleaned_lung.csv'>Cleaned dataset</a> &middot; <a href='cox_results.csv'>Cox results CSV</a> &middot; <a href='proportional_hazards_tests.csv'>PH tests CSV</a> &middot; <a href='analysis_objects.rds'>Saved R objects</a> &middot; <a href='session_info.txt'>Session information</a></p>",
  "<p>Method documentation: <a href='https://stat.ethz.ch/R-manual/R-devel/library/survival/html/lung.html'>lung dataset</a>, <a href='https://stat.ethz.ch/R-manual/R-devel/library/survival/html/survdiff.html'>survdiff</a>, <a href='https://stat.ethz.ch/R-manual/R-devel/library/survival/html/cox.zph.html'>cox.zph</a>.</p>",
  "</main></body></html>")
writeLines(html, out("survival_report.html"), useBytes = TRUE)
cat(paste(summary_text, collapse = "\n"), "\n\nReport: ", out("survival_report.html"), "\n", sep = "")
