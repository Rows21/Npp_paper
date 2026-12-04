#!/usr/bin/env Rscript
# Run: Rscript --vanilla survival_workflow.R [output_directory]
# Dependencies: base/recommended R packages only (survival, splines).

main <- function() {
  options(stringsAsFactors = FALSE, digits = 7)
  if (!requireNamespace("survival", quietly = TRUE)) {
    stop("Package 'survival' is required. Install it with install.packages('survival').")
  }
  suppressPackageStartupMessages(library(survival))
  args <- commandArgs(trailingOnly = TRUE)
  script_arg <- grep("^--file=", commandArgs(), value = TRUE)
  script_dir <- if (length(script_arg)) {
    dirname(normalizePath(sub("^--file=", "", script_arg[1]), mustWork = TRUE))
  } else getwd()
  out <- if (length(args)) args[1] else file.path(script_dir, "results")
  dir.create(out, recursive = TRUE, showWarnings = FALSE)
  out <- normalizePath(out, winslash = "/", mustWork = TRUE)
  for (subdir in c("tables", "figures", "models")) {
    dir.create(file.path(out, subdir), showWarnings = FALSE)
  }
  csv <- function(x, name) write.csv(x, file.path(out, "tables", paste0(name, ".csv")),
                                    row.names = FALSE, na = "")
  p_fmt <- function(x) vapply(x, function(p) format.pval(p, digits = 4, eps = 0.0001), character(1))
  colors <- c(Male = "#2563A6", Female = "#BD3B67")
  theme <- function() par(family = "sans", col.axis = "#374151", col.lab = "#1F2937",
                          col.main = "#111827", las = 1, bty = "l")
  save_plot <- function(name, draw, width = 10, height = 7) {
    for (ext in c("png", "pdf")) {
      path <- file.path(out, "figures", paste0(name, ".", ext))
      if (ext == "png") png(path, width = width, height = height, units = "in", res = 180)
      else pdf(path, width = width, height = height, useDingbats = FALSE)
      tryCatch({theme(); draw()}, finally = dev.off())
    }
  }

  # 1. Clean the same analysis cohort for every analysis.
  raw <- survival::lung[, c("time", "status", "age", "sex", "ph.ecog")]
  source_row <- seq_len(nrow(raw))
  complete <- complete.cases(raw)
  finite <- Reduce(`&`, lapply(raw, is.finite))
  valid <- finite & raw$time > 0 & raw$status %in% c(1, 2) & raw$sex %in% c(1, 2)
  keep <- complete & valid
  keep[is.na(keep)] <- FALSE
  dat <- raw[keep, , drop = FALSE]
  source_row <- source_row[keep]
  dat$status <- as.integer(dat$status == 2)
  dat$sex <- factor(dat$sex, levels = c(1, 2), labels = c("Male", "Female"))
  # Explicit treatment contrast makes Male the reference regardless of user options.
  contrasts(dat$sex) <- contr.treatment(levels(dat$sex), base = 1)
  stopifnot(nrow(dat) > 0, !anyNA(dat), all(dat$time > 0),
            all(dat$status %in% 0:1), nlevels(droplevels(dat$sex)) == 2,
            sum(dat$status) > 0)
  audit <- data.frame(
    stage = c("Original observations", "Removed: missing retained variables",
              "Removed: invalid/nonfinite values after complete cases", "Cleaned observations"),
    n = c(nrow(raw), sum(!complete), sum(complete & !keep), nrow(dat)))
  summarize_group <- function(d, label) data.frame(
    group = label, n = nrow(d), events = sum(d$status), censored = sum(d$status == 0),
    age_mean = mean(d$age), age_sd = sd(d$age), age_median = median(d$age),
    time_median_days = median(d$time), time_min_days = min(d$time), time_max_days = max(d$time))
  cohort <- rbind(summarize_group(dat, "Overall"),
                  do.call(rbind, lapply(levels(dat$sex), function(s) {
                    summarize_group(dat[dat$sex == s, ], s)
                  })))
  missing <- data.frame(variable = names(raw), missing_n = colSums(is.na(raw)))
  ecog_counts <- as.data.frame(table(sex = dat$sex, ph.ecog = dat$ph.ecog), responseName = "n")
  csv(dat, "cleaned_lung")
  csv(audit, "cleaning_audit")
  csv(cohort, "cohort_summary")
  csv(missing, "missingness")
  csv(ecog_counts, "ecog_distribution")
  csv(data.frame(cleaned_row = seq_len(nrow(dat)), original_lung_row = source_row), "row_mapping")

  # 2. Kaplan-Meier estimation and a nondirectional, two-group log-rank test.
  km <- survfit(Surv(time, status) ~ sex, data = dat, conf.type = "log-log", conf.int = 0.95)
  lr <- survdiff(Surv(time, status) ~ sex, data = dat, rho = 0)
  lr_df <- length(lr$n) - 1L
  lr_p <- pchisq(lr$chisq, df = lr_df, lower.tail = FALSE)
  lr_table <- data.frame(test = "Two-sided log-rank", chi_square = unname(lr$chisq),
                         df = lr_df, p_value = lr_p)
  csv(lr_table, "log_rank_test")
  lr_groups <- data.frame(sex = sub("sex=", "", names(lr$n)), n = as.numeric(lr$n),
                          observed_events = as.numeric(lr$obs), expected_events = as.numeric(lr$exp))
  csv(lr_groups, "log_rank_groups")
  km_matrix <- summary(km)$table
  km_tab <- data.frame(sex = sub("sex=", "", rownames(km_matrix)),
    n = km_matrix[, "records"], events = km_matrix[, "events"],
    median_survival_days = km_matrix[, "median"],
    median_lower_95_days = km_matrix[, "0.95LCL"],
    median_upper_95_days = km_matrix[, "0.95UCL"], row.names = NULL)
  csv(km_tab, "km_summary")
  km_all <- summary(km, censored = TRUE)
  csv(data.frame(sex = sub("sex=", "", as.character(km_all$strata)), time_days = km_all$time,
                 n_risk = km_all$n.risk, n_event = km_all$n.event, n_censored = km_all$n.censor,
                 survival = km_all$surv, standard_error = km_all$std.err,
                 lower_95 = km_all$lower, upper_95 = km_all$upper), "km_estimates")
  risk_times <- seq(0, floor(max(dat$time) / 200) * 200, by = 200)
  risk <- summary(km, times = risk_times, extend = FALSE)
  risk_table <- data.frame(sex = sub("sex=", "", as.character(risk$strata)),
                           time_days = risk$time, n_risk = risk$n.risk,
                           survival = risk$surv, lower_95 = risk$lower, upper_95 = risk$upper)
  # Complete the risk grid with zeroes after a group's last observation; do not
  # extrapolate its survival probability beyond observed follow-up.
  risk_grid <- expand.grid(sex = levels(dat$sex), time_days = risk_times)
  risk_table <- merge(risk_grid, risk_table, by = c("sex", "time_days"), all.x = TRUE, sort = TRUE)
  risk_table$n_risk[is.na(risk_table$n_risk)] <- 0L
  csv(risk_table, "km_risk_table")
  save_plot("kaplan_meier_by_sex", function() {
    layout(matrix(1:2, ncol = 1), heights = c(4.4, 1.2))
    par(mar = c(3, 5, 4, 2))
    plot(km, col = colors, lwd = 2.3, lty = 1, conf.int = TRUE, mark.time = TRUE,
         xlab = "", ylab = "Survival probability", xlim = c(0, max(dat$time)),
         ylim = c(0, 1), xaxt = "n", main = "Kaplan-Meier survival by sex")
    axis(1, at = risk_times)
    legend("topright", legend = levels(dat$sex), col = colors, lwd = 2.3, bty = "n")
    mtext(sprintf("95%% log-log confidence intervals; ticks mark censoring | Log-rank p = %s", p_fmt(lr_p)),
          side = 3, line = 0.4, cex = 0.8)
    par(mar = c(4, 5, 1.5, 2))
    plot(NA, xlim = c(0, max(dat$time)), ylim = c(0.6, 2.4), xlab = "Time (days)",
         ylab = "", xaxt = "n", yaxt = "n", bty = "n")
    axis(1, at = risk_times)
    axis(2, at = c(2, 1), labels = levels(dat$sex), tick = FALSE)
    mtext("Number at risk (immediately before time)", side = 3, adj = 0, line = 0, cex = 0.85)
    for (i in seq_along(levels(dat$sex))) {
      s <- levels(dat$sex)[i]
      r <- risk_table[risk_table$sex == s, ]
      text(r$time_days, rep(3 - i, nrow(r)), r$n_risk, col = colors[i], cex = 0.9)
    }
    layout(1)
  })

  # 3. Cox model: linear age (per year), Female vs Male, linear ECOG (per point).
  fit <- coxph(Surv(time, status) ~ age + sex + ph.ecog, data = dat,
               ties = "efron", x = TRUE, y = TRUE, model = TRUE, na.action = na.fail)
  fit_summary <- summary(fit, conf.int = 0.95)
  cf <- fit_summary$coefficients
  ci <- fit_summary$conf.int
  cox_table <- data.frame(
    term = rownames(cf),
    comparison = c("Age (per year)", "Female vs Male", "ECOG score (per point)"),
    coefficient = cf[, "coef"], standard_error = cf[, "se(coef)"],
    hazard_ratio = cf[, "exp(coef)"], lower_95 = ci[, "lower .95"],
    upper_95 = ci[, "upper .95"], z_statistic = cf[, "z"], p_value = cf[, "Pr(>|z|)"],
    row.names = NULL)
  stopifnot(fit$n == nrow(dat), fit$nevent == sum(dat$status),
            all(is.finite(coef(fit))), all(cox_table$lower_95 < cox_table$upper_95))
  csv(cox_table, "cox_coefficients")
  save_plot("cox_forest", function() {
    par(mar = c(5, 11, 4.5, 10))
    y <- rev(seq_len(nrow(cox_table)))
    xlimits <- range(c(0.45, 2.2, cox_table$lower_95 * 0.85, cox_table$upper_95 * 1.15))
    plot(NA, log = "x", xlim = xlimits, ylim = c(0.5, 4), yaxt = "n", xaxt = "n",
         xlab = "Adjusted hazard ratio (log scale)", ylab = "", bty = "n",
         main = "Cox proportional hazards model")
    abline(v = 1, col = "#6B7280", lty = 2)
    segments(cox_table$lower_95, y, cox_table$upper_95, y, col = "#2563A6", lwd = 2.5)
    points(cox_table$hazard_ratio, y, pch = 18, cex = 1.8, col = "#2563A6")
    axis(2, at = y, labels = cox_table$comparison, tick = FALSE)
    ticks <- c(0.5, 0.75, 1, 1.5, 2)
    axis(1, at = ticks, labels = ticks)
    annotation_x <- xlimits[2] * 1.12
    text(annotation_x, y, sprintf("%.3f [%.3f, %.3f]\np = %s", cox_table$hazard_ratio,
         cox_table$lower_95, cox_table$upper_95, p_fmt(cox_table$p_value)),
         adj = 0, xpd = NA, cex = 0.85)
    text(annotation_x, 3.7, "HR [95% CI]", adj = 0, xpd = NA, font = 2, cex = 0.9)
    mtext(sprintf("N = %d; deaths = %d; Efron ties; Male reference", fit$n, fit$nevent),
          side = 3, line = 0.5, cex = 0.85)
  }, width = 11, height = 6)

  # 4. Schoenfeld tests and diagnostic plots.
  ph <- cox.zph(fit, transform = "km", terms = TRUE, global = TRUE)
  ph_table <- data.frame(term = rownames(ph$table), chi_square = ph$table[, "chisq"],
                         df = ph$table[, "df"], p_value = ph$table[, "p"], row.names = NULL)
  csv(ph_table, "proportional_hazards_tests")
  csv(data.frame(event_time_days = ph$time, transformed_time = ph$x, ph$y,
                 check.names = FALSE), "scaled_schoenfeld_residuals")
  save_plot("schoenfeld_diagnostics", function() {
    par(mfrow = c(1, 3), mar = c(4, 4.3, 3, 1), oma = c(2, 0, 3, 0))
    labels <- c("Age (per year)", "Female vs Male", "ECOG score (per point)")
    for (i in seq_along(labels)) {
      plot(ph, var = i, resid = TRUE, se = TRUE, col = "#2563A6", pch = 20,
           cex = 0.55, xlab = "Time (days; KM-transformed axis)", ylab = "Estimated coefficient over time")
      abline(h = coef(fit)[i], lty = 3, col = "#BD3B67", lwd = 1.5)
      title(main = sprintf("%s\nPH test p = %s", labels[i], p_fmt(ph_table$p_value[i])), cex.main = 0.95)
    }
    mtext("Scaled Schoenfeld residuals and smoothed time-varying coefficients", outer = TRUE, line = 1, font = 2)
    mtext("Dashed bands: approximate +/-2 SE | Pink horizontal line: fitted constant coefficient", outer = TRUE, side = 1, cex = 0.85)
  }, width = 14, height = 5.8)

  deviance <- residuals(fit, type = "deviance")
  martingale <- residuals(fit, type = "martingale")
  dfbetas <- residuals(fit, type = "dfbetas")
  # Some survival versions return this matrix without column names.
  colnames(dfbetas) <- names(coef(fit))
  influence <- apply(abs(dfbetas), 1, max)
  influence_cutoff <- 2 / sqrt(nrow(dat))
  residual_table <- data.frame(cleaned_row = seq_len(nrow(dat)), original_lung_row = source_row,
    linear_predictor = fit$linear.predictors, martingale = martingale,
    deviance = deviance, dfbetas_age = dfbetas[, "age"],
    dfbetas_sexFemale = dfbetas[, "sexFemale"], dfbetas_ph.ecog = dfbetas[, "ph.ecog"],
    max_absolute_dfbetas = influence, influence_screen_flag = influence > influence_cutoff)
  csv(residual_table, "residuals_and_influence")
  reduced_age <- coxph(Surv(time, status) ~ sex + ph.ecog, data = dat, ties = "efron")
  reduced_ecog <- coxph(Surv(time, status) ~ age + sex, data = dat, ties = "efron")
  age_martingale <- residuals(reduced_age, type = "martingale")
  ecog_martingale <- residuals(reduced_ecog, type = "martingale")
  save_plot("residual_and_influence_diagnostics", function() {
    par(mfrow = c(2, 2), mar = c(4.5, 4.5, 3, 1), oma = c(1, 0, 2, 0))
    plot(fit$linear.predictors, deviance, pch = 19, col = adjustcolor(colors[1], 0.55),
         xlab = "Fitted linear predictor", ylab = "Deviance residual", main = "Residual pattern and outliers")
    abline(h = 0, lty = 2, col = "gray50")
    lines(lowess(fit$linear.predictors, deviance), col = colors[2], lwd = 2)
    plot(dat$age, age_martingale, pch = 19, col = adjustcolor(colors[1], 0.5),
         xlab = "Age (years)", ylab = "Martingale residual (age omitted)", main = "Age functional-form screen")
    lines(lowess(dat$age, age_martingale), col = colors[2], lwd = 2)
    plot(dat$ph.ecog, ecog_martingale, pch = 1, col = adjustcolor(colors[1], 0.5),
         xlab = "ECOG score", ylab = "Martingale residual (ECOG omitted)",
         xaxt = "n", main = "ECOG functional-form screen")
    axis(1, at = sort(unique(dat$ph.ecog)))
    means <- tapply(ecog_martingale, dat$ph.ecog, mean)
    lines(as.numeric(names(means)), means, type = "b", col = colors[2], lwd = 2, pch = 19)
    plot(source_row, influence, ylim = c(0, max(influence) * 1.13),
         pch = 19, col = ifelse(influence > influence_cutoff, colors[2], colors[1]),
         xlab = "Original lung dataset row", ylab = "Maximum absolute standardized DFBETA",
         main = "Influence screen")
    abline(h = influence_cutoff, lty = 2, col = "gray40")
    top <- head(order(influence, decreasing = TRUE), 3)
    text(source_row[top], influence[top], labels = source_row[top], pos = 3, cex = 0.75)
    mtext(sprintf("Dashed influence threshold: 2/sqrt(N) = %.3f; flags prompt review, not deletion", influence_cutoff),
          side = 1, outer = TRUE, line = 0, cex = 0.8)
  }, width = 11, height = 9)

  # Supplementary nested likelihood-ratio screens for the linear score assumptions.
  nonlinear_age <- coxph(Surv(time, status) ~ splines::ns(age, df = 3) + sex + ph.ecog,
                         data = dat, ties = "efron")
  categorical_ecog <- coxph(Surv(time, status) ~ age + sex + factor(ph.ecog),
                           data = dat, ties = "efron")
  compare_nested <- function(alternative, label) {
    statistic <- 2 * (as.numeric(logLik(alternative)) - as.numeric(logLik(fit)))
    df <- attr(logLik(alternative), "df") - attr(logLik(fit), "df")
    data.frame(check = label, chi_square = statistic, df = df,
               p_value = pchisq(statistic, df, lower.tail = FALSE))
  }
  form_tests <- rbind(compare_nested(nonlinear_age, "Age: natural spline (3 df) vs linear"),
                      compare_nested(categorical_ecog, "ECOG: categorical vs linear score"))
  csv(form_tests, "functional_form_tests")

  saveRDS(list(data = dat, original_row = source_row, km = km, log_rank = lr,
               cox = fit, ph = ph, nonlinear_age = nonlinear_age,
               categorical_ecog = categorical_ecog), file.path(out, "models", "analysis_objects.rds"))
  capture.output(sessionInfo(), file = file.path(out, "session_info.txt"))
  capture.output({
    cat("CLEANING AUDIT\n"); print(audit, row.names = FALSE)
    cat("\nCLEANED COHORT\n"); print(cohort, row.names = FALSE)
    cat("\nTWO-SIDED LOG-RANK TEST\n"); print(lr_table, row.names = FALSE)
    cat("\nKAPLAN-MEIER SUMMARY\n"); print(km_tab, row.names = FALSE)
    cat("\nCOX MODEL\n"); print(fit_summary)
    cat("\nPROPORTIONAL HAZARDS TESTS (KM transform)\n"); print(ph)
    cat("\nSUPPLEMENTARY FUNCTIONAL-FORM TESTS\n"); print(form_tests, row.names = FALSE)
    cat(sprintf("\nInfluence flags: %d of %d, using maximum |DFBETAS| > %.4f\n",
                sum(influence > influence_cutoff), nrow(dat), influence_cutoff))
  }, file = file.path(out, "analysis_summary.txt"))

  # Self-contained HTML report: PNGs embedded as data URIs, no extra packages.
  escape <- function(x) {
    x <- gsub("&", "&amp;", as.character(x), fixed = TRUE)
    x <- gsub("<", "&lt;", x, fixed = TRUE)
    gsub(">", "&gt;", x, fixed = TRUE)
  }
  html_table <- function(d, pcols = "p_value") {
    rows <- vapply(seq_len(nrow(d)), function(i) {
      cells <- vapply(names(d), function(nm) {
        x <- d[[nm]][i]
        value <- if (nm %in% pcols) p_fmt(x) else if (is.numeric(x)) {
          if (is.na(x)) "NA" else if (x == round(x)) as.character(x) else sprintf("%.4f", x)
        } else as.character(x)
        paste0("<td>", escape(value), "</td>")
      }, character(1))
      paste0("<tr>", paste(cells, collapse = ""), "</tr>")
    }, character(1))
    paste0("<div class='table-wrap'><table><thead><tr>",
      paste0("<th>", escape(names(d)), "</th>", collapse = ""),
      "</tr></thead><tbody>", paste(rows, collapse = ""), "</tbody></table></div>")
  }
  base64_file <- function(path) {
    bytes <- as.integer(readBin(path, "raw", n = file.info(path)$size))
    padding <- (3 - length(bytes) %% 3) %% 3
    bytes <- c(bytes, rep(0L, padding))
    triples <- matrix(bytes, ncol = 3, byrow = TRUE)
    indices <- cbind(bitwShiftR(triples[, 1], 2),
      bitwShiftL(bitwAnd(triples[, 1], 3), 4) + bitwShiftR(triples[, 2], 4),
      bitwShiftL(bitwAnd(triples[, 2], 15), 2) + bitwShiftR(triples[, 3], 6),
      bitwAnd(triples[, 3], 63))
    alphabet <- strsplit("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/", "")[[1]]
    chars <- alphabet[as.vector(t(indices)) + 1L]
    if (padding) chars[(length(chars) - padding + 1L):length(chars)] <- "="
    paste(chars, collapse = "")
  }
  figure <- function(name, alt) paste0("<figure><img alt='", escape(alt),
    "' src='data:image/png;base64,", base64_file(file.path(out, "figures", paste0(name, ".png"))),
    "'><figcaption>", escape(alt), "</figcaption></figure>")
  global_p <- ph_table$p_value[ph_table$term == "GLOBAL"]
  ph_interpretation <- if (global_p < 0.05) {
    "The global test indicates evidence against proportional hazards at the 0.05 level; review the time-varying coefficient plots before interpreting constant hazard ratios."
  } else {
    "The global test does not detect a proportional hazards departure at the 0.05 level. This does not establish that proportional hazards holds; inspect the smooth curves and their uncertainty as well."
  }
  significant_terms <- ph_table$term[ph_table$term != "GLOBAL" & ph_table$p_value < 0.05]
  term_interpretation <- if (length(significant_terms)) {
    paste("Term-level tests below 0.05:", paste(significant_terms, collapse = ", "), ".")
  } else "No individual term-level proportional hazards test is below 0.05."
  report <- c(
    "<!doctype html><html lang='en'><head><meta charset='utf-8'>",
    "<meta name='viewport' content='width=device-width,initial-scale=1'>",
    "<title>Lung survival analysis</title><style>",
    "body{font:16px/1.6 system-ui,sans-serif;color:#1f2937;background:#f4f6fa;margin:0}main{max-width:1120px;margin:30px auto;background:white;padding:36px;border-radius:12px}h1,h2{color:#123459;line-height:1.25}h2{margin-top:36px}p{max-width:95ch}.subtitle{color:#576579}.metrics{display:flex;flex-wrap:wrap;gap:16px}.metric{background:#edf3fa;padding:16px 24px;border-radius:8px}.metric strong{display:block;font-size:30px;color:#123459}.table-wrap{overflow:auto}table{border-collapse:collapse;width:100%;font-size:14px}th,td{padding:9px 11px;text-align:left;border-bottom:1px solid #dce3eb;white-space:nowrap}th{background:#edf3fa}figure{margin:24px 0}img{max-width:100%;height:auto}figcaption{color:#576579;font-size:14px}code{background:#edf3fa;padding:2px 5px}@media print{body{background:white}main{padding:0;margin:0}figure{break-inside:avoid}}",
    "</style></head><body><main><h1>Lung survival analysis</h1>",
    sprintf("<p class='subtitle'>Executed in R %s with survival %s. Source: NCCTG advanced lung cancer data.</p>",
            getRversion(), packageVersion("survival")),
    sprintf("<div class='metrics'><div class='metric'><strong>%d</strong>Patients analyzed</div><div class='metric'><strong>%d</strong>Deaths</div><div class='metric'><strong>%d</strong>Censored</div></div>",
            nrow(dat), sum(dat$status), sum(dat$status == 0)),
    "<h2>Data preparation</h2><p>Retained time, status, age, sex, and ph.ecog. Removed incomplete records, nonfinite values, nonpositive times, status outside 1/2, and sex outside 1/2. Re-encoded status as 1 = death and 0 = censored. Sex is a factor with Male as reference and Female as the second level. All analyses use this same complete-case cohort. Time is in days; age is in years.</p>",
    html_table(audit), html_table(cohort),
    "<p>The median observed time above combines deaths and censoring and is not the Kaplan-Meier median survival. ECOG is a physician-rated performance score; larger scores indicate worse function.</p>",
    html_table(ecog_counts),
    "<h2>Kaplan-Meier estimation and log-rank comparison</h2>",
    "<p>Survival estimates use pointwise 95% log-log confidence intervals. The log-rank test is the standard nondirectional (two-sided) comparison, computed from a chi-square statistic with one degree of freedom; its upper-tail chi-square probability is already the two-sided test p-value.</p>",
    html_table(lr_table), html_table(km_tab), figure("kaplan_meier_by_sex", "Kaplan-Meier curves with 95% confidence intervals, censoring marks, and numbers at risk."),
    "<h2>Multivariable Cox regression</h2>",
    "<p>Model: Surv(time, status) ~ age + sex + ph.ecog, using Efron's method for tied event times. Age and ECOG are linear numeric predictors. All hazard ratios are adjusted for the other predictors; intervals and p-values are two-sided Wald results. The Female comparison uses Male as reference.</p>",
    html_table(cox_table), figure("cox_forest", "Adjusted hazard ratios and 95% confidence intervals on a logarithmic scale."),
    sprintf("<p>Female vs Male: adjusted HR %.3f (95%% CI %.3f to %.3f), p = %s. Each additional ECOG point: HR %.3f (95%% CI %.3f to %.3f), p = %s. Each additional year of age: HR %.3f (95%% CI %.3f to %.3f), p = %s.</p>",
      cox_table$hazard_ratio[2], cox_table$lower_95[2], cox_table$upper_95[2], p_fmt(cox_table$p_value[2]),
      cox_table$hazard_ratio[3], cox_table$lower_95[3], cox_table$upper_95[3], p_fmt(cox_table$p_value[3]),
      cox_table$hazard_ratio[1], cox_table$lower_95[1], cox_table$upper_95[1], p_fmt(cox_table$p_value[1])),
    "<h2>Proportional hazards diagnostics</h2><p>Schoenfeld residual score tests use the Kaplan-Meier time transformation, with individual term tests and a global test. A horizontal true coefficient function is consistent with proportional hazards. Dashed bands in the plots are approximate pointwise uncertainty bands.</p>",
    html_table(ph_table), paste0("<p>", ph_interpretation, " ", term_interpretation, "</p>"),
    figure("schoenfeld_diagnostics", "Schoenfeld diagnostics for all three fitted coefficients; time labels are days on a KM-transformed axis."),
    "<h2>Additional residual and influence diagnostics</h2><p>Deviance residuals screen for unusual observations. Martingale residual plots use reduced models omitting the displayed predictor to screen its functional form. ECOG points overlap because the score is discrete; the pink line connects group means. Standardized DFBETAs screen sensitivity to individual observations.</p>",
    figure("residual_and_influence_diagnostics", "Deviance, functional-form, and influence screens."),
    sprintf("<p>%d observations exceed the screening threshold max |DFBETAS| &gt; 2/sqrt(N) = %.3f. These are review flags, not formal hypothesis tests or reasons to automatically exclude patients. Original row IDs and residuals are exported in residuals_and_influence.csv.</p>", sum(influence > influence_cutoff), influence_cutoff),
    "<p>Supplementary likelihood-ratio tests compare linear age with a natural spline (3 df) and linear ECOG with categorical ECOG. They are exploratory and do not replace graphical assessment; sparse ECOG categories limit interpretation.</p>",
    html_table(form_tests),
    "<h2>Interpretation and reproducibility</h2><p>These are observational associations, not causal treatment effects. Interpretation assumes independent observations and noninformative censoring conditional on modeled covariates. Complete-case deletion can introduce bias when missingness is informative. Proportional hazards tests do not assess every model assumption. All reported p-values are unadjusted.</p>",
    "<p>Run <code>Rscript --vanilla survival_workflow.R</code>, optionally followed by an output directory. The workflow needs only base/recommended R packages. It exports cleaned data, an exclusion audit, all numeric results and residuals as CSV, every figure as PNG and PDF, fitted objects as RDS, a text summary, and session information. This HTML file embeds all four figures and can be shared by itself.</p>",
    "<p>Documentation: <a href='https://stat.ethz.ch/R-manual/R-devel/library/survival/html/lung.html'>lung data and coding</a>; <a href='https://stat.ethz.ch/R-manual/R-devel/library/survival/html/survdiff.html'>log-rank test</a>; <a href='https://stat.ethz.ch/R-manual/R-devel/library/survival/html/cox.zph.html'>Schoenfeld tests</a>.</p>",
    "</main></body></html>")
  writeLines(report, file.path(out, "survival_report.html"), useBytes = TRUE)
  cat(sprintf("Analysis complete. N = %d; deaths = %d; censored = %d.\n", nrow(dat), sum(dat$status), sum(dat$status == 0)))
  print(lr_table, row.names = FALSE)
  print(cox_table, row.names = FALSE)
  print(ph_table, row.names = FALSE)
  cat("Report:", file.path(out, "survival_report.html"), "\n")
  invisible(list(data = dat, km = km, cox = fit, ph = ph))
}

main()
