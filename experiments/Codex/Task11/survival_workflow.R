# End-to-end survival analysis of survival::lung.
# Run: Rscript --vanilla survival_workflow.R [output_directory]
# Dependency: survival (a recommended R package); no network access is needed.

main <- function() {
  if (!requireNamespace("survival", quietly = TRUE)) {
    stop("The 'survival' package is required. Install it with install.packages('survival').")
  }
  suppressPackageStartupMessages(library(survival))
  options(stringsAsFactors = FALSE, width = 110)
  args <- commandArgs(trailingOnly = TRUE)
  out <- if (length(args)) args[1L] else "results"
  dir.create(out, recursive = TRUE, showWarnings = FALSE)
  out <- normalizePath(out, winslash = "/", mustWork = TRUE)
  csv <- function(x, filename) write.csv(x, file.path(out, filename), row.names = FALSE, na = "")
  ptext <- function(p) ifelse(p < 0.001, "<0.001", sprintf("%.4f", p))
  escape <- function(x) {
    x <- gsub("&", "&amp;", as.character(x), fixed = TRUE)
    x <- gsub("<", "&lt;", x, fixed = TRUE)
    gsub(">", "&gt;", x, fixed = TRUE)
  }
  html_table <- function(x) {
    header <- paste0("<tr>", paste0("<th>", escape(names(x)), "</th>", collapse = ""), "</tr>")
    rows <- vapply(seq_len(nrow(x)), function(i) {
      paste0("<tr>", paste0("<td>", escape(unlist(x[i, ], use.names = FALSE)), "</td>", collapse = ""), "</tr>")
    }, character(1))
    paste0("<div class='table-wrap'><table><thead>", header, "</thead><tbody>",
           paste(rows, collapse = "\n"), "</tbody></table></div>")
  }
  save_plot <- function(name, draw, width = 9, height = 6) {
    for (type in c("png", "pdf")) {
      path <- file.path(out, paste0(name, ".", type))
      if (type == "png") png(path, width = width, height = height, units = "in", res = 170)
      else pdf(path, width = width, height = height, useDingbats = FALSE)
      tryCatch({
        par(family = "sans", col.axis = "#354052", col.lab = "#243044",
            col.main = "#15253b", las = 1)
        draw()
      }, finally = dev.off())
    }
  }

  # 1. Load and clean only the five variables requested.
  raw <- survival::lung[, c("time", "status", "age", "sex", "ph.ecog")]
  complete <- complete.cases(raw)
  complete_data <- raw[complete, , drop = FALSE]
  valid <- with(complete_data, is.finite(time) & time > 0 & status %in% c(1, 2) & sex %in% c(1, 2))
  clean <- complete_data[valid, , drop = FALSE]
  clean$status <- as.integer(clean$status == 2)
  clean$sex <- factor(clean$sex, levels = c(1, 2), labels = c("Male", "Female"))
  stopifnot(nrow(clean) > 0, all(clean$time > 0), all(clean$status %in% c(0L, 1L)),
            !anyNA(clean), all(table(clean$sex) > 0), sum(clean$status) > 0)
  retained_source_rows <- as.integer(rownames(clean))
  rownames(clean) <- NULL
  flow <- data.frame(
    stage = c("Original dataset", "Removed: missing requested variables", "Removed: invalid time/status/sex after missingness", "Cleaned dataset"),
    n = c(nrow(raw), sum(!complete), sum(!valid), nrow(clean)))
  missing <- data.frame(variable = names(raw), missing = colSums(is.na(raw)))
  summarize_group <- function(d, label) data.frame(
    group = label, n = nrow(d), events = sum(d$status), censored = sum(d$status == 0),
    age_mean = mean(d$age), age_sd = sd(d$age), age_median = median(d$age),
    time_min_days = min(d$time), time_median_days = median(d$time), time_max_days = max(d$time))
  counts <- do.call(rbind, c(list(summarize_group(clean, "Overall")),
    lapply(levels(clean$sex), function(s) summarize_group(clean[clean$sex == s, ], s))))
  ecog_counts <- as.data.frame(table(sex = clean$sex, ph.ecog = clean$ph.ecog), responseName = "n")
  csv(clean, "cleaned_lung.csv")
  csv(data.frame(clean_row = seq_len(nrow(clean)), source_row = retained_source_rows), "source_row_map.csv")
  csv(flow, "cleaning_flow.csv")
  csv(missing, "missingness.csv")
  csv(counts, "sample_summary.csv")
  csv(ecog_counts, "ecog_counts.csv")

  # 2. Kaplan-Meier curves and the ordinary (rho = 0) log-rank test.
  km <- survfit(Surv(time, status) ~ sex, data = clean, conf.type = "log-log")
  lr <- survdiff(Surv(time, status) ~ sex, data = clean, rho = 0)
  lr_df <- length(lr$n) - 1L
  lr_p <- pchisq(lr$chisq, df = lr_df, lower.tail = FALSE)
  logrank <- data.frame(test = "Two-sided log-rank", chi_square = unname(lr$chisq), df = lr_df, p_value = lr_p)
  km_summary <- as.data.frame(summary(km)$table)
  km_summary <- data.frame(group = sub("sex=", "", rownames(km_summary), fixed = TRUE), km_summary, row.names = NULL, check.names = FALSE)
  event_km <- summary(km, censored = TRUE)
  km_steps <- data.frame(group = sub("sex=", "", as.character(event_km$strata), fixed = TRUE),
    time_days = event_km$time, n_risk = event_km$n.risk, n_event = event_km$n.event,
    n_censored = event_km$n.censor, survival = event_km$surv, lower_95 = event_km$lower, upper_95 = event_km$upper)
  checkpoints <- c(0, 180, 365, 730)
  fixed_km <- summary(km, times = checkpoints, extend = FALSE)
  km_at_times <- data.frame(group = sub("sex=", "", as.character(fixed_km$strata), fixed = TRUE),
    time_days = fixed_km$time, n_risk = fixed_km$n.risk, survival = fixed_km$surv,
    lower_95 = fixed_km$lower, upper_95 = fixed_km$upper)
  csv(logrank, "logrank_test.csv")
  csv(km_summary, "km_summary.csv")
  csv(km_steps, "km_curve_estimates.csv")
  csv(km_at_times, "km_at_selected_times.csv")

  colors <- c("#2563a6", "#b83e66")
  save_plot("kaplan_meier_by_sex", function() {
    layout(matrix(c(1, 2), ncol = 1), heights = c(4.1, 1.2))
    par(mar = c(3.2, 4.6, 3.6, 1.5))
    xmax <- ceiling(max(clean$time) / 100) * 100
    plot(km, col = colors, lty = 1:2, lwd = 2.2, conf.int = FALSE, mark.time = TRUE,
      xlim = c(0, xmax), ylim = c(0, 1), xaxs = "i", yaxs = "i",
      xlab = "Time since enrollment (days)", ylab = "Survival probability",
      main = "Kaplan-Meier survival by sex")
    lines(km, col = colors, lty = 3, lwd = 0.8, conf.int = TRUE, mark.time = FALSE)
    lines(km, col = colors, lty = 1:2, lwd = 2.2, conf.int = FALSE, mark.time = FALSE)
    legend("topright", legend = levels(clean$sex), col = colors, lty = 1:2, lwd = 2.2, bty = "n")
    legend("bottomleft", legend = paste0("Log-rank: chi-square = ", sprintf("%.3f", lr$chisq),
      "; df = ", lr_df, "; p ", if (lr_p < 0.001) "< 0.001" else paste0("= ", ptext(lr_p))), bty = "n", cex = 0.9)
    mtext("Dotted confidence limits: 95%; tick marks: censored observations", side = 3, line = 0.3, cex = 0.75)
    par(mar = c(2.5, 4.6, 1.8, 1.5))
    plot(NA, xlim = c(0, xmax), ylim = c(0.5, 2.5), xaxs = "i", xlab = "", ylab = "", xaxt = "n", yaxt = "n", bty = "n")
    axis(1, at = checkpoints)
    axis(2, at = c(2, 1), labels = levels(clean$sex), tick = FALSE, line = 0, cex.axis = 0.85)
    for (i in seq_along(levels(clean$sex))) {
      nr <- vapply(checkpoints, function(t) sum(clean$sex == levels(clean$sex)[i] & clean$time >= t), numeric(1))
      text(checkpoints, rep(3 - i, length(checkpoints)), nr, col = colors[i], xpd = NA)
    }
    mtext("Number at risk (immediately before each time)", side = 3, line = 0.2, adj = 0, cex = 0.85)
  }, height = 7)

  # 3. Adjusted Cox model. Efron handling of tied event times; Male reference.
  fit <- coxph(Surv(time, status) ~ age + sex + ph.ecog, data = clean,
               ties = "efron", x = TRUE, y = TRUE, model = TRUE, na.action = na.fail)
  fit_summary <- summary(fit)
  coefficients <- fit_summary$coefficients
  ci <- fit_summary$conf.int
  labels <- c("Age (per year)", "Female vs Male", "ECOG (per point)")
  cox_table <- data.frame(term = rownames(coefficients), comparison = labels,
    coefficient = coefficients[, "coef"], standard_error = coefficients[, "se(coef)"],
    hazard_ratio = ci[, "exp(coef)"], lower_95 = ci[, "lower .95"], upper_95 = ci[, "upper .95"],
    z = coefficients[, "z"], p_value = coefficients[, "Pr(>|z|)"], row.names = NULL)
  csv(cox_table, "cox_regression.csv")
  save_plot("cox_forest_plot", function() {
    par(mar = c(5, 11, 4, 2))
    y <- rev(seq_len(nrow(cox_table)))
    plot(cox_table$hazard_ratio, y, log = "x", xlim = c(0.35, 2.5), ylim = c(0.5, 3.8),
      yaxt = "n", pch = 19, cex = 1.3, col = colors[1],
      xlab = "Adjusted hazard ratio (logarithmic scale)", ylab = "", main = "Cox proportional hazards model")
    abline(v = 1, lty = 2, col = "#7b8795")
    segments(cox_table$lower_95, y, cox_table$upper_95, y, col = colors[1], lwd = 2)
    axis(2, at = y, labels = labels, tick = FALSE)
    text(cox_table$hazard_ratio, y + 0.25,
      sprintf("%.2f (%.2f-%.2f)", cox_table$hazard_ratio, cox_table$lower_95, cox_table$upper_95), cex = 0.9)
    mtext("Points: adjusted hazard ratios; lines: 95% Wald confidence intervals", side = 3, line = 0.3, cex = 0.8)
  }, height = 4.8)

  # 4. Schoenfeld tests and plots; additional residual/influence diagnostics.
  ph <- cox.zph(fit, transform = "km", terms = TRUE, global = TRUE)
  ph_table <- data.frame(term = rownames(ph$table), chi_square = ph$table[, "chisq"],
    df = ph$table[, "df"], p_value = ph$table[, "p"], row.names = NULL)
  csv(ph_table, "proportional_hazards_tests.csv")
  csv(data.frame(event_time_days = ph$time, transformed_time = ph$x, ph$y, check.names = FALSE),
      "scaled_schoenfeld_residuals.csv")
  save_plot("schoenfeld_diagnostics", function() {
    par(mfrow = c(1, 3), mar = c(4.3, 4.1, 3.1, 1), oma = c(2, 0, 2, 0))
    for (i in seq_len(ncol(ph$y))) {
      plot(ph, var = i, resid = TRUE, se = TRUE, col = colors[1], pch = 16, cex = 0.45,
           xlab = "Time (days; KM-transformed spacing)", ylab = "Estimated coefficient over time")
      abline(h = coef(fit)[i], lty = 3, col = colors[2], lwd = 1.8)
      title(main = paste0(labels[i], "\np = ", ptext(ph_table$p_value[i])), cex.main = 0.95)
    }
    mtext("Scaled Schoenfeld residual diagnostics", outer = TRUE, side = 3, line = 0.5, font = 2, cex = 1.1)
    mtext("Solid curve: smooth beta(t); dashed bands: +/-2 SE; horizontal dotted line: fitted constant coefficient",
          outer = TRUE, side = 1, line = 0.3, cex = 0.78)
  }, width = 13, height = 5.3)

  martingale <- residuals(fit, type = "martingale")
  deviance <- residuals(fit, type = "deviance")
  dfbetas <- residuals(fit, type = "dfbetas")
  colnames(dfbetas) <- paste0("dfbetas_", names(coef(fit)))
  partial_age <- martingale + coef(fit)["age"] * clean$age
  partial_ecog <- martingale + coef(fit)["ph.ecog"] * clean$ph.ecog
  diagnostics <- data.frame(clean_row = seq_len(nrow(clean)), source_row = retained_source_rows,
    linear_predictor = fit$linear.predictors, martingale = martingale, deviance = deviance,
    partial_age = partial_age, partial_ecog = partial_ecog, dfbetas, check.names = FALSE)
  csv(diagnostics, "residuals_and_influence.csv")
  save_plot("residual_and_influence_diagnostics", function() {
    par(mfrow = c(2, 2), mar = c(4.3, 4.5, 3, 1), oma = c(0, 0, 2, 0))
    plot(clean$age, partial_age, pch = 16, cex = 0.65, col = adjustcolor(colors[1], 0.5),
         xlab = "Age (years)", ylab = "Partial martingale residual", main = "Age functional form")
    abline(a = 0, b = coef(fit)["age"], lty = 2, col = "#6b7280", lwd = 2)
    lines(lowess(clean$age, partial_age), col = colors[2], lwd = 2)
    legend("topleft", c("LOWESS", "Fitted linear effect"), col = c(colors[2], "#6b7280"), lty = c(1, 2), bty = "n", cex = 0.75)
    plot(clean$ph.ecog, partial_ecog, pch = 16, cex = 0.65, col = adjustcolor(colors[1], 0.4),
         xlab = "Physician ECOG score", ylab = "Partial martingale residual", main = "ECOG functional form", xaxt = "n")
    axis(1, at = sort(unique(clean$ph.ecog)))
    abline(a = 0, b = coef(fit)["ph.ecog"], lty = 2, col = "#6b7280", lwd = 2)
    ecog_means <- aggregate(partial_ecog, list(score = clean$ph.ecog), mean)
    lines(ecog_means$score, ecog_means$x, type = "b", pch = 18, col = colors[2], lwd = 2)
    legend("topleft", c("Mean at each score", "Fitted linear effect"), col = c(colors[2], "#6b7280"), lty = c(1, 2), bty = "n", cex = 0.75)
    plot(fit$linear.predictors, deviance, pch = 16, cex = 0.65, col = adjustcolor(colors[1], 0.6),
         ylim = range(deviance) + c(-0.2, 0.4),
         xlab = "Centered linear predictor", ylab = "Deviance residual", main = "Residual pattern / unusual observations")
    abline(h = 0, lty = 2, col = "#6b7280")
    lines(lowess(fit$linear.predictors, deviance), col = colors[2], lwd = 2)
    flagged <- head(order(abs(deviance), decreasing = TRUE), 3L)
    text(fit$linear.predictors[flagged], deviance[flagged], labels = retained_source_rows[flagged], pos = 3, cex = 0.75)
    matplot(seq_len(nrow(clean)), dfbetas, type = "p", pch = c(16, 17, 15), cex = 0.65,
            col = c(colors, "#43835c"), xlab = "Cleaned observation index", ylab = "Standardized coefficient change (DFBETAS)",
            main = "Influence on each coefficient")
    abline(h = c(-1, 1) * 2 / sqrt(nrow(clean)), lty = 2, col = "#8b9199")
    legend("topright", legend = names(coef(fit)), col = c(colors, "#43835c"), pch = c(16, 17, 15), bty = "n", cex = 0.72)
    mtext("Functional form, residual, and influence checks", outer = TRUE, side = 3, line = 0.4, font = 2)
  }, width = 11, height = 9)

  # Save fitted objects and the exact runtime environment for reproducibility.
  saveRDS(list(data = clean, source_rows = retained_source_rows, km = km, logrank = lr,
               cox = fit, ph = ph), file.path(out, "analysis_objects.rds"))
  capture.output(sessionInfo(), file = file.path(out, "session_info.txt"))

  # Self-contained report: embed PNG images so the HTML travels as a single file.
  base64 <- function(bytes) {
    alphabet <- strsplit("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/", "", fixed = TRUE)[[1]]
    n <- length(bytes)
    padding <- (3L - n %% 3L) %% 3L
    b <- matrix(c(as.integer(bytes), rep(0L, padding)), ncol = 3L, byrow = TRUE)
    idx <- cbind(b[, 1L] %/% 4L, (b[, 1L] %% 4L) * 16L + b[, 2L] %/% 16L,
                 (b[, 2L] %% 16L) * 4L + b[, 3L] %/% 64L, b[, 3L] %% 64L) + 1L
    encoded <- alphabet[as.vector(t(idx))]
    if (padding) encoded[seq.int(length(encoded) - padding + 1L, length(encoded))] <- "="
    paste0(encoded, collapse = "")
  }
  figure <- function(name, caption) {
    path <- file.path(out, paste0(name, ".png"))
    bytes <- readBin(path, what = "raw", n = file.info(path)$size)
    paste0("<figure><img alt='", escape(caption), "' src='data:image/png;base64,", base64(bytes),
           "'><figcaption>", escape(caption), "</figcaption></figure>")
  }
  display_counts <- counts[, c("group", "n", "events", "censored", "age_mean", "age_sd")]
  display_counts$age_mean <- sprintf("%.1f", display_counts$age_mean)
  display_counts$age_sd <- sprintf("%.1f", display_counts$age_sd)
  names(display_counts) <- c("Group", "N", "Deaths", "Censored", "Mean age", "SD age")
  display_cox <- data.frame(Predictor = labels, Beta = sprintf("%.4f", cox_table$coefficient),
    HR = sprintf("%.3f", cox_table$hazard_ratio),
    `95% CI` = sprintf("%.3f to %.3f", cox_table$lower_95, cox_table$upper_95),
    `Wald p` = ptext(cox_table$p_value), check.names = FALSE)
  display_ph <- data.frame(Term = ph_table$term, `Chi-square` = sprintf("%.3f", ph_table$chi_square),
    df = ph_table$df, p = ptext(ph_table$p_value), check.names = FALSE)
  display_km <- data.frame(Group = km_summary$group, `Median days` = km_summary$median,
    `Lower 95% CI` = km_summary[["0.95LCL"]], `Upper 95% CI` = km_summary[["0.95UCL"]], check.names = FALSE)
  global_p <- ph_table$p_value[ph_table$term == "GLOBAL"]
  ph_interpretation <- if (global_p < 0.05) {
    "The global test provides evidence against proportional hazards at the 5% level. Inspect individual terms and plots; time-varying effects or stratification should be considered before treating hazard ratios as constant over time."
  } else {
    "The global test does not detect a proportional hazards violation at the 5% level. This does not establish that hazards are proportional; consider the smooth coefficient curves and uncertainty bands as well."
  }
  individual_terms <- ph_table$term[ph_table$term != "GLOBAL" & ph_table$p_value < 0.05]
  term_note <- if (length(individual_terms)) paste0("Individual terms with p < 0.05: ", paste(individual_terms, collapse = ", "), ".") else "No individual term has a Schoenfeld test p-value below 0.05."
  report <- paste0(
    "<!doctype html><html lang='en'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width, initial-scale=1'>",
    "<title>Lung survival analysis</title><style>body{font-family:system-ui,sans-serif;max-width:1080px;margin:40px auto;padding:0 24px;color:#243044;line-height:1.6}h1,h2{color:#15253b;line-height:1.25}h2{margin-top:40px}table{border-collapse:collapse;width:100%;font-size:0.95rem}th,td{padding:10px 14px;border-bottom:1px solid #dbe2ea;text-align:right}th:first-child,td:first-child{text-align:left}th{background:#edf3f9}.table-wrap{overflow-x:auto}img{width:100%;height:auto}figure{margin:24px 0}figcaption{color:#566579;font-size:.9rem}.lead{background:#edf3f9;padding:18px 22px;border-left:4px solid #2563a6}code{background:#edf3f9;padding:2px 5px}a{color:#2563a6}@media print{body{margin:0;max-width:none}figure,table{break-inside:avoid}}</style></head><body>",
    "<h1>Survival in the NCCTG lung cancer dataset</h1><p>Executed in R ", escape(as.character(getRversion())),
    " with survival ", escape(as.character(packageVersion("survival"))), ".</p>",
    "<p class='lead'>The cleaned analysis includes <strong>", nrow(clean), " patients</strong>, <strong>", sum(clean$status),
    " deaths</strong>, and <strong>", sum(clean$status == 0), " censored observations</strong>. All analyses use this same complete-case cohort.</p>",
    "<h2>Data loading and preprocessing</h2><p>Loaded <code>survival::lung</code>; retained only time, status, age, sex, and ph.ecog. Removed missing values in these variables, then excluded nonpositive/nonfinite times, status codes outside 1/2, and sex codes outside 1/2. Recoded status as 1=death (original 2) and 0=censored (original 1); sex is a factor with Male as the reference and Female as the second level. Time is measured in days; age in years.</p>",
    html_table(flow), html_table(display_counts), "<p>Age and ECOG are modeled numerically. The ECOG hazard ratio assumes the same multiplicative hazard change for each one-point increase. Sample time summaries describe observed follow-up, not Kaplan-Meier survival medians.</p>",
    "<h2>Kaplan-Meier survival and log-rank test</h2><p>The ordinary, unadjusted two-sided log-rank test (rho=0) gives chi-square = <strong>",
    sprintf("%.4f", lr$chisq), "</strong>, df = ", lr_df, ", p = <strong>", format(lr_p, digits = 6),
    "</strong>. The chi-square upper-tail probability tests any difference in the two survival distributions; it is not doubled.</p>",
    html_table(display_km), figure("kaplan_meier_by_sex", "Kaplan-Meier curves with log-log 95% confidence limits, censoring marks, and numbers at risk."),
    "<h2>Multivariable Cox proportional hazards model</h2><p><code>Surv(time, status) ~ age + sex + ph.ecog</code>, with Efron handling of tied event times. All hazard ratios are mutually adjusted. Confidence intervals and coefficient p-values use two-sided Wald inference.</p>",
    html_table(display_cox), "<p>Female versus Male has an adjusted hazard ratio of ", sprintf("%.3f", cox_table$hazard_ratio[2]),
    ". Each one-point increase in ECOG has an adjusted hazard ratio of ", sprintf("%.3f", cox_table$hazard_ratio[3]),
    "; each additional year of age has a hazard ratio of ", sprintf("%.3f", cox_table$hazard_ratio[1]),
    ". Hazard ratios describe instantaneous hazards, not survival probability ratios. These observational associations do not establish causation.</p>",
    figure("cox_forest_plot", "Adjusted hazard ratios and 95% confidence intervals; reference line at HR=1."),
    "<h2>Proportional hazards assumption</h2><p>Schoenfeld residual score tests use <code>cox.zph</code> with the Kaplan-Meier transformation of time, one test per predictor, and a global test.</p>",
    html_table(display_ph), "<p>", ph_interpretation, " ", term_note, "</p>",
    figure("schoenfeld_diagnostics", "Scaled Schoenfeld residuals and smooth time-dependent coefficients. A constant coefficient would follow a horizontal line; bands are approximately plus/minus two standard errors."),
    "<h2>Additional diagnostics and interpretation limits</h2>",
    figure("residual_and_influence_diagnostics", "Partial martingale residuals assess numeric functional forms; deviance residuals identify unusual observations; DFBETAS describe influence on coefficients."),
    "<p>In the age panel, compare the LOWESS curve with the fitted linear effect; in the ECOG panel, compare score-level means with the fitted line. These are exploratory checks, especially for sparse ECOG levels. The deviance panel labels the three largest absolute residuals by original dataset row. DFBETAS reference lines at +/-2/sqrt(N) are screening guides, not formal tests or automatic deletion rules. No observations were removed on the basis of these diagnostics.</p>",
    "<p>The model assumes linear log-hazard effects for age and ECOG, independent patients, and noninformative censoring conditional on included predictors. Schoenfeld tests assess proportionality, not these other assumptions. Complete-case analysis can be biased if missingness is informative; tail estimates are imprecise when few patients remain at risk. Model selection or external validation was not performed.</p>",
    "<h2>Reproducibility and outputs</h2><p>Run <code>Rscript --vanilla survival_workflow.R [output_directory]</code>. The default directory is <code>results</code>. The script exports cleaned data, the cleaning audit, summary tables, full Kaplan-Meier estimates, regression and PH-test tables, residuals, PNG/PDF plots, fitted objects in <code>analysis_objects.rds</code>, <code>analysis_summary.txt</code>, and <code>session_info.txt</code>. This report embeds its figures and can be shared as one HTML file.</p>",
    "<h2>Method references</h2><ul><li><a href='https://stat.ethz.ch/R-manual/R-devel/library/survival/html/lung.html'>survival: lung dataset and coding</a></li>",
    "<li><a href='https://stat.ethz.ch/R-manual/R-devel/library/survival/html/coxph.html'>survival: Cox regression</a></li>",
    "<li><a href='https://stat.ethz.ch/R-manual/R-devel/library/survival/html/cox.zph.html'>survival: Schoenfeld proportional hazards tests</a></li>",
    "<li><a href='https://stat.ethz.ch/R-manual/R-devel/library/survival/html/plot.cox.zph.html'>survival: diagnostic plotting</a></li></ul></body></html>")
  writeLines(report, file.path(out, "survival_report.html"), useBytes = TRUE)

  summary_text <- capture.output({
    cat("LUNG SURVIVAL ANALYSIS\n\nData cleaning\n")
    print(flow, row.names = FALSE)
    cat("\nSample summary\n"); print(counts, row.names = FALSE)
    cat("\nECOG counts\n"); print(ecog_counts, row.names = FALSE)
    cat("\nKaplan-Meier summary\n"); print(km_summary, row.names = FALSE)
    cat("\nTwo-sided log-rank test\n"); print(logrank, row.names = FALSE)
    cat("\nCox regression: age + sex + ph.ecog; Efron ties; Male reference\n")
    print(cox_table, row.names = FALSE)
    cat("\nProportional hazards tests (KM transform)\n"); print(ph_table, row.names = FALSE)
    cat("\n", ph_interpretation, "\n", term_note, "\n", sep = "")
    cat("\nFull Cox model summary\n"); print(fit_summary)
    cat("\nCleaned variable summary\n"); print(summary(clean))
  })
  writeLines(summary_text, file.path(out, "analysis_summary.txt"))
  cat(paste(summary_text, collapse = "\n"), "\n")
  cat("\nOutput directory:", out, "\n")
  invisible(list(data = clean, km = km, cox = fit, ph = ph, output_dir = out))
}

main()
