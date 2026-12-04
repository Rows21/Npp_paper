#!/usr/bin/env Rscript
# Run: Rscript --vanilla survival_workflow.R [output_directory]
# Uses only base R and the recommended survival package; no downloads required.

main <- function() {
  if (!requireNamespace("survival", quietly = TRUE)) {
    stop("Install the 'survival' package before running this workflow.")
  }
  suppressPackageStartupMessages(library(survival))
  options(contrasts = c("contr.treatment", "contr.poly"), digits = 7)
  args <- commandArgs(trailingOnly = TRUE)
  out <- if (length(args)) args[[1L]] else "results"
  dir.create(out, recursive = TRUE, showWarnings = FALSE)
  if (!dir.exists(out)) stop("Cannot create output directory: ", out)
  out <- normalizePath(out, winslash = "/", mustWork = TRUE)
  save_csv <- function(x, name) {
    write.csv(x, file.path(out, paste0(name, ".csv")), row.names = FALSE,
              na = "", fileEncoding = "UTF-8")
  }
  p_fmt <- function(x) trimws(format.pval(x, digits = 4, eps = 1e-10))

  # 1. Load the packaged data and clean only the requested five variables.
  raw <- survival::lung[, c("time", "status", "age", "sex", "ph.ecog")]
  original_rows <- seq_len(nrow(raw))
  complete <- complete.cases(raw)
  finite <- Reduce(`&`, lapply(raw, is.finite))
  valid_time <- is.finite(raw$time) & raw$time > 0
  valid_status <- raw$status %in% c(1, 2)
  valid_sex <- raw$sex %in% c(1, 2)
  keep <- complete & finite & valid_time & valid_status & valid_sex
  # Counts are sequential, so every excluded record is counted exactly once.
  passes <- list(complete, finite, valid_time, valid_status, valid_sex)
  remaining <- rep(TRUE, nrow(raw))
  audit <- data.frame(
    stage = c("Original records", "Remove missing values in selected variables",
              "Remove non-finite values", "Remove non-positive/invalid times",
              "Remove invalid original status codes", "Remove invalid sex codes"),
    excluded = 0L, remaining = nrow(raw)
  )
  for (i in seq_along(passes)) {
    next_remaining <- remaining & passes[[i]]
    audit$excluded[i + 1L] <- sum(remaining) - sum(next_remaining)
    audit$remaining[i + 1L] <- sum(next_remaining)
    remaining <- next_remaining
  }
  dat <- raw[keep, , drop = FALSE]
  source_rows <- original_rows[keep]
  dat$status <- as.integer(dat$status == 2L)  # 1=death, 0=censored
  dat$sex <- factor(dat$sex, levels = c(1, 2), labels = c("Male", "Female"))
  stopifnot(nrow(dat) > 0L, all(dat$time > 0),
            all(dat$status %in% c(0L, 1L)), !anyNA(dat),
            identical(levels(dat$sex), c("Male", "Female")),
            all(table(dat$sex) > 0L), sum(dat$status) > 0L,
            identical(remaining, keep))

  summarize_group <- function(d, label) {
    data.frame(group = label, n = nrow(d), events = sum(d$status),
               censored = sum(d$status == 0),
               age_mean = mean(d$age), age_sd = sd(d$age),
               age_median = median(d$age), age_q1 = unname(quantile(d$age, 0.25)),
               age_q3 = unname(quantile(d$age, 0.75)),
               observed_time_median_days = median(d$time),
               observed_time_min_days = min(d$time),
               observed_time_max_days = max(d$time),
               ecog_median = median(d$ph.ecog))
  }
  cohort <- do.call(rbind, c(list(summarize_group(dat, "Overall")),
    lapply(levels(dat$sex), function(g) summarize_group(dat[dat$sex == g, ], g))))
  ecog_counts <- as.data.frame(table(sex = dat$sex, ph.ecog = dat$ph.ecog))
  names(ecog_counts)[3L] <- "n"
  row_map <- data.frame(cleaned_row = seq_len(nrow(dat)), source_row = source_rows)
  exclusions <- data.frame(source_row = original_rows[!keep], raw[!keep, , drop = FALSE])
  save_csv(dat, "cleaned_lung")
  save_csv(audit, "preprocessing_audit")
  save_csv(cohort, "cohort_summary")
  save_csv(ecog_counts, "ecog_distribution")
  save_csv(row_map, "source_row_map")
  save_csv(exclusions, "excluded_records")

  # 2. Kaplan-Meier estimates with pointwise 95% log-log confidence intervals.
  km <- survfit(Surv(time, status) ~ sex, data = dat,
                conf.int = 0.95, conf.type = "log-log")
  logrank <- survdiff(Surv(time, status) ~ sex, data = dat, rho = 0)
  logrank_df <- length(logrank$n) - 1L
  logrank_p <- pchisq(logrank$chisq, df = logrank_df, lower.tail = FALSE)
  logrank_table <- data.frame(test = "Two-sided log-rank (rho=0)",
                             chisq = unname(logrank$chisq), df = logrank_df,
                             p_value = unname(logrank_p))
  km_summary <- summary(km, censored = TRUE)
  km_table <- data.frame(sex = sub("^sex=", "", as.character(km_summary$strata)),
    time_days = km_summary$time, n_risk = km_summary$n.risk,
    n_events = km_summary$n.event, n_censored = km_summary$n.censor,
    survival = km_summary$surv, se = km_summary$std.err,
    lower_95 = km_summary$lower, upper_95 = km_summary$upper)
  km_medians <- as.data.frame(summary(km)$table)
  km_medians <- data.frame(sex = sub("^sex=", "", rownames(km_medians)),
    n = km_medians$records, events = km_medians$events,
    median_days = km_medians$median, lower_95 = km_medians[["0.95LCL"]],
    upper_95 = km_medians[["0.95UCL"]], row.names = NULL)
  risk_times <- pretty(c(0, max(dat$time)), n = 6)
  risk_times <- risk_times[risk_times >= 0 & risk_times <= max(dat$time)]
  at_risk <- expand.grid(sex = levels(dat$sex), time_days = risk_times,
                         stringsAsFactors = FALSE)
  at_risk$n_risk <- mapply(function(g, t) sum(dat$sex == g & dat$time >= t),
                          at_risk$sex, at_risk$time_days)
  save_csv(logrank_table, "logrank_test")
  save_csv(km_table, "km_estimates")
  save_csv(km_medians, "km_median_survival")
  save_csv(at_risk, "km_numbers_at_risk")

  # 3. Adjusted Cox model: age and ECOG enter as linear numeric predictors.
  fit <- coxph(Surv(time, status) ~ age + sex + ph.ecog, data = dat,
               ties = "efron", x = TRUE, y = TRUE, model = TRUE,
               na.action = na.fail, singular.ok = FALSE)
  fit_summary <- summary(fit, conf.int = 0.95)
  coefficients <- fit_summary$coefficients
  ci <- fit_summary$conf.int
  term_labels <- c("Age (per year)", "Female vs Male", "ECOG score (per point)")
  cox_table <- data.frame(term = rownames(coefficients), label = term_labels,
    coefficient = coefficients[, "coef"], standard_error = coefficients[, "se(coef)"],
    hazard_ratio = coefficients[, "exp(coef)"], lower_95 = ci[, "lower .95"],
    upper_95 = ci[, "upper .95"], z = coefficients[, "z"],
    p_value = coefficients[, "Pr(>|z|)"], row.names = NULL)
  save_csv(cox_table, "cox_results")

  # 4. Schoenfeld score tests use the KM time transform, including global test.
  ph <- cox.zph(fit, transform = "km", terms = TRUE, global = TRUE)
  ph_table <- data.frame(term = rownames(ph$table), chisq = ph$table[, "chisq"],
                         df = ph$table[, "df"], p_value = ph$table[, "p"],
                         row.names = NULL)
  save_csv(ph_table, "proportional_hazards_tests")
  schoenfeld <- data.frame(event_time_days = ph$time, transformed_time = ph$x, ph$y,
                           check.names = FALSE)
  save_csv(schoenfeld, "scaled_schoenfeld_residuals")
  deviance <- residuals(fit, type = "deviance")
  dfbetas <- residuals(fit, type = "dfbetas")
  colnames(dfbetas) <- names(coef(fit))
  diagnostic_data <- data.frame(source_row = source_rows, time_days = dat$time,
    status = dat$status, linear_predictor = predict(fit, type = "lp"),
    martingale = residuals(fit, type = "martingale"), deviance = deviance,
    dfbetas, check.names = FALSE)
  save_csv(diagnostic_data, "residuals_and_influence")

  # Omitted-covariate martingale residuals help assess numeric functional forms.
  # ECOG is discrete with only four observed values: its plot is descriptive.
  no_age <- coxph(Surv(time, status) ~ sex + ph.ecog, data = dat, ties = "efron")
  no_ecog <- coxph(Surv(time, status) ~ age + sex, data = dat, ties = "efron")
  mart_age <- residuals(no_age, type = "martingale")
  mart_ecog <- residuals(no_ecog, type = "martingale")

  # Draw every figure to PNG, PDF, and SVG. SVG figures are embedded in report.html.
  draw_figure <- function(name, draw, width = 9, height = 6) {
    render <- function(open_device) {
      open_device()
      on.exit(dev.off(), add = TRUE)
      par(family = "sans", col = "#263238", col.axis = "#455A64",
          col.lab = "#263238", col.main = "#172B4D", las = 1, bty = "l")
      draw()
    }
    render(function() png(file.path(out, paste0(name, ".png")),
                           width = width, height = height, units = "in", res = 160))
    render(function() pdf(file.path(out, paste0(name, ".pdf")),
                           width = width, height = height, useDingbats = FALSE))
    render(function() svg(file.path(out, paste0(name, ".svg")),
                           width = width, height = height))
  }
  colors <- c("#0072B2", "#D55E00")
  draw_km <- function() {
    layout(matrix(c(1, 2), ncol = 1), heights = c(4.5, 1.3))
    par(mar = c(2.8, 5, 3.5, 2))
    plot(km, col = colors, lwd = 2, lty = 1, conf.int = FALSE,
         mark.time = TRUE, xlim = c(0, max(dat$time)), ylim = c(0, 1),
         xlab = "", ylab = "Survival probability", xaxt = "n",
         main = "Kaplan-Meier survival by sex")
    for (i in seq_along(levels(dat$sex))) {
      group_km <- km[i]
      lines(c(0, group_km$time), c(1, group_km$lower), type = "s",
            col = colors[i], lty = 3, lwd = 1)
      lines(c(0, group_km$time), c(1, group_km$upper), type = "s",
            col = colors[i], lty = 3, lwd = 1)
    }
    axis(1, at = risk_times)
    legend("topright", legend = levels(dat$sex), col = colors, lwd = 2,
           lty = 1, bty = "n")
    mtext(paste0("Log-rank: chi-square = ", formatC(logrank$chisq, digits = 3, format = "f"),
                 ", df = ", logrank_df, ", p = ", p_fmt(logrank_p)),
          side = 3, line = 0.25, cex = 0.85)
    par(mar = c(3.5, 5, 1.5, 2))
    plot.new()
    plot.window(xlim = c(0, max(dat$time)), ylim = c(0.5, 2.5))
    axis(1, at = risk_times)
    axis(2, at = c(2, 1), labels = levels(dat$sex), tick = FALSE)
    title(main = "Number at risk", cex.main = 0.9, line = 0.1)
    mtext("Time (days)", side = 1, line = 2.5)
    for (i in seq_along(levels(dat$sex))) {
      g <- levels(dat$sex)[i]
      text(risk_times, 3 - i, labels = at_risk$n_risk[at_risk$sex == g], col = colors[i])
    }
  }
  draw_forest <- function() {
    par(mar = c(5, 11, 4, 2))
    y <- rev(seq_len(nrow(cox_table)))
    limits <- range(c(cox_table$lower_95, cox_table$upper_95, 1)) * c(0.8, 1.2)
    plot(cox_table$hazard_ratio, y, log = "x", xlim = limits,
         ylim = c(0.5, 3.8), yaxt = "n", pch = 19, col = "#0072B2", cex = 1.4,
         xlab = "Adjusted hazard ratio (log scale)", ylab = "",
         main = "Cox proportional hazards model")
    abline(v = 1, lty = 2, col = "#78909C")
    segments(cox_table$lower_95, y, cox_table$upper_95, y,
             col = "#0072B2", lwd = 2)
    axis(2, at = y, labels = term_labels, tick = FALSE)
    labels <- sprintf("%.3f (%.3f-%.3f); p=%s", cox_table$hazard_ratio,
                       cox_table$lower_95, cox_table$upper_95,
                       p_fmt(cox_table$p_value))
    text(cox_table$hazard_ratio, y + 0.28, labels = labels, cex = 0.85)
    mtext("Points: adjusted HR; bars: 95% Wald confidence intervals", side = 3,
          line = 0.3, cex = 0.85)
  }
  draw_schoenfeld <- function() {
    par(mfrow = c(1, 3), mar = c(4.5, 4.8, 3.5, 1.2), oma = c(0, 0, 2.5, 0))
    for (i in seq_len(ncol(ph$y))) {
      plot(ph, var = i, resid = TRUE, se = TRUE, col = "#0072B2",
           pch = 16, cex = 0.4,
           xlab = "Time (days; KM-transformed spacing)",
           ylab = "Estimated time-varying coefficient",
           main = paste0(colnames(ph$y)[i], "\np = ", p_fmt(ph_table$p_value[i])))
      abline(h = coef(fit)[i], col = "#D55E00", lty = 2, lwd = 1.5)
    }
    mtext(paste0("Scaled Schoenfeld residuals | Global PH test p = ",
                 p_fmt(ph$table["GLOBAL", "p"])), outer = TRUE, line = 0.5,
          cex = 1.05)
  }
  draw_functional <- function() {
    par(mfrow = c(1, 2), mar = c(4.5, 4.8, 3, 1))
    plot(dat$age, mart_age, pch = 16, col = adjustcolor(colors[1], 0.45),
         xlab = "Age (years)", ylab = "Martingale residual (model without age)",
         main = "Age functional form")
    abline(h = 0, lty = 2, col = "#78909C")
    lines(lowess(dat$age, mart_age), col = colors[2], lwd = 2)
    boxplot(mart_ecog ~ dat$ph.ecog, col = "#DBEAF1",
            xlab = "ECOG performance score", ylab = "Martingale residual (model without ECOG)",
            main = "ECOG functional form")
    abline(h = 0, lty = 2, col = "#78909C")
    means <- tapply(mart_ecog, dat$ph.ecog, mean)
    points(seq_along(means), means, pch = 19, col = colors[2])
  }
  draw_influence <- function() {
    par(mfrow = c(2, 2), mar = c(4.2, 4.8, 3, 1))
    residual_limits <- range(deviance) + c(-0.1, 0.1) * diff(range(deviance))
    plot(predict(fit, type = "lp"), deviance, pch = 16, ylim = residual_limits,
         col = adjustcolor(colors[1], 0.5), xlab = "Fitted linear predictor",
         ylab = "Deviance residual", main = "Residual outliers")
    abline(h = 0, col = "#78909C", lty = 2)
    largest <- order(abs(deviance), decreasing = TRUE)[1:3]
    text(predict(fit, type = "lp")[largest], deviance[largest],
         labels = source_rows[largest], pos = 3, cex = 0.75)
    for (i in seq_len(ncol(dfbetas))) {
      plot(source_rows, dfbetas[, i], type = "h", col = colors[1],
           xlab = "Original dataset row", ylab = "Standardized DFBETA",
           main = colnames(dfbetas)[i])
      abline(h = 0, lty = 2, col = "#78909C")
      largest <- which.max(abs(dfbetas[, i]))
      text(source_rows[largest], dfbetas[largest, i],
           labels = source_rows[largest], pos = if (dfbetas[largest, i] > 0) 1 else 3,
           cex = 0.8)
    }
  }
  draw_figure("kaplan_meier_by_sex", draw_km, 9, 7)
  draw_figure("cox_forest_plot", draw_forest, 10, 5)
  draw_figure("schoenfeld_diagnostics", draw_schoenfeld, 14, 5)
  draw_figure("functional_form_diagnostics", draw_functional, 11, 5)
  draw_figure("residual_influence_diagnostics", draw_influence, 11, 8)

  # Save fitted objects and execution details for reproducibility.
  saveRDS(list(data = dat, preprocessing = audit, km = km, logrank = logrank,
               cox = fit, proportional_hazards = ph), file.path(out, "analysis_objects.rds"))
  writeLines(capture.output(sessionInfo()), file.path(out, "session_info.txt"))
  writeLines(c("CLEANED DATA", capture.output(summary(dat)), "\nKAPLAN-MEIER",
    capture.output(km), "\nLOG-RANK", capture.output(logrank_table), "\nCOX MODEL",
    capture.output(fit_summary), "\nPROPORTIONAL HAZARDS", capture.output(ph)),
    file.path(out, "analysis_summary.txt"))

  # Self-contained HTML report embeds SVG markup, so it can be shared on its own.
  escape_html <- function(x) {
    x <- gsub("&", "&amp;", as.character(x), fixed = TRUE)
    x <- gsub("<", "&lt;", x, fixed = TRUE)
    x <- gsub(">", "&gt;", x, fixed = TRUE)
    x <- gsub('"', "&quot;", x, fixed = TRUE)
    x
  }
  html_table <- function(d) {
    headers <- paste0("<th>", escape_html(names(d)), "</th>", collapse = "")
    rows <- apply(as.matrix(d), 1L, function(row) paste0("<tr>",
      paste0("<td>", escape_html(row), "</td>", collapse = ""), "</tr>"))
    paste0("<div class='table-wrap'><table><thead><tr>", headers,
           "</tr></thead><tbody>", paste(rows, collapse = ""), "</tbody></table></div>")
  }
  image_html <- function(name, caption) {
    svg_text <- readLines(file.path(out, paste0(name, ".svg")), warn = FALSE)
    start <- grep("<svg", svg_text, fixed = TRUE)[1L]
    svg_text <- svg_text[start:length(svg_text)]
    # Cairo generates reused IDs such as glyph0-0; namespace each embedded image.
    svg_text <- gsub('id="', paste0('id="', name, "-"), svg_text, fixed = TRUE)
    svg_text <- gsub('href="#', paste0('href="#', name, "-"), svg_text, fixed = TRUE)
    svg_text <- gsub('url(#', paste0('url(#', name, "-"), svg_text, fixed = TRUE)
    paste0("<figure>", paste(svg_text, collapse = "\n"), "<figcaption>",
           escape_html(caption), "</figcaption></figure>")
  }
  cox_display <- data.frame(Predictor = term_labels,
    Coefficient = sprintf("%.4f", cox_table$coefficient),
    HR = sprintf("%.4f", cox_table$hazard_ratio),
    `95% CI` = sprintf("%.4f to %.4f", cox_table$lower_95, cox_table$upper_95),
    `Wald p` = p_fmt(cox_table$p_value), check.names = FALSE)
  ph_display <- data.frame(Term = ph_table$term,
    `Chi-square` = sprintf("%.4f", ph_table$chisq), df = ph_table$df,
    p = p_fmt(ph_table$p_value), check.names = FALSE)
  median_display <- km_medians
  names(median_display) <- c("Sex", "N", "Deaths", "KM median (days)", "Lower 95% CI", "Upper 95% CI")
  global_p <- ph$table["GLOBAL", "p"]
  significant_terms <- ph_table$term[ph_table$term != "GLOBAL" & ph_table$p_value < 0.05]
  ph_interpretation <- if (global_p < 0.05) {
    "The global test indicates evidence against proportional hazards at the 0.05 level. Consider time-varying effects or a suitable stratified model before relying on constant hazard ratios."
  } else {
    "The global test does not detect a departure from proportional hazards at the 0.05 level. This is not proof that the assumption holds; review the residual trends and uncertainty, particularly late in follow-up."
  }
  if (length(significant_terms)) ph_interpretation <- paste(ph_interpretation,
    "Individual terms with p &lt; 0.05:", paste(significant_terms, collapse = ", "), ".")
  report <- c(
    "<!doctype html><html lang='en'><head><meta charset='UTF-8'>",
    "<meta name='viewport' content='width=device-width, initial-scale=1'>",
    "<title>Survival analysis of the lung dataset</title>",
    "<style>body{font:16px/1.55 system-ui,sans-serif;color:#263238;max-width:1180px;margin:36px auto;padding:0 24px}h1,h2{color:#172b4d}h2{margin-top:2.2em}table{border-collapse:collapse;font-size:14px;width:100%}th,td{text-align:left;padding:9px 12px;border-bottom:1px solid #dbe3e8}th{background:#edf3f7}.table-wrap{overflow-x:auto}figure{margin:24px 0}svg{width:100%;height:auto}figcaption{font-size:14px;color:#546e7a}code{background:#edf3f7;padding:2px 5px}.result{padding:16px 20px;background:#edf3f7;border-left:4px solid #0072b2}@media print{body{max-width:none;margin:0}figure,table{break-inside:avoid}}</style></head><body>",
    "<h1>Survival analysis of the lung dataset</h1>",
    paste0("<p>Executed with ", escape_html(R.version.string), " and survival ",
           escape_html(as.character(packageVersion("survival"))), ".</p>"),
    sprintf("<p class='result'><strong>Cleaned cohort:</strong> %d patients, %d deaths, and %d censored observations. Log-rank chi-square = %.4f (df = %d), p = %s. Global proportional hazards test p = %s.</p>",
      nrow(dat), sum(dat$status), sum(dat$status == 0L), logrank$chisq,
      logrank_df, p_fmt(logrank_p), p_fmt(global_p)),
    "<h2>Data loading and preprocessing</h2>",
    "<p>The packaged <code>survival::lung</code> dataset was loaded locally. Only time, status, age, sex, and ph.ecog were used. Complete cases with finite numeric values, positive time, original status in {1, 2}, and sex in {1, 2} were retained. Original status 2 was recoded to 1 (death), and original status 1 to 0 (censored). Sex is a factor with Male as the reference level and Female as the comparison level. Survival time is measured in days; age is in years.</p>",
    html_table(audit),
    html_table(cohort[, c("group", "n", "events", "censored", "age_mean", "age_sd", "ecog_median")]),
    "<p>The full descriptive summaries, ECOG counts, excluded records, and original row mapping are saved as CSV files. The median observed time in cohort_summary.csv is descriptive and is not an estimate of median survival or follow-up.</p>",
    "<h2>Kaplan-Meier analysis and log-rank test</h2>",
    "<p>Sex-specific Kaplan-Meier curves use pointwise 95% log-log confidence intervals. Tick marks indicate censoring. At-risk counts are computed immediately before each displayed time. The two-sided log-rank test uses rho = 0 and a chi-square reference distribution with one degree of freedom.</p>",
    html_table(logrank_table), html_table(median_display),
    image_html("kaplan_meier_by_sex", "Dotted confidence curves show pointwise 95% intervals; the lower panel shows the number at risk."),
    "<h2>Multivariable Cox regression</h2>",
    "<p><code>Surv(time, status) ~ age + sex + ph.ecog</code>, using Efron handling of tied event times. Age and ECOG score enter as numeric linear effects on log hazard. Hazard ratios compare a one-year age increase, Female with Male, or a one-point ECOG increase, holding the other predictors fixed. Confidence intervals and two-sided p-values use Wald inference.</p>",
    html_table(cox_display),
    sprintf("<p>Adjusted female-versus-male HR = %.3f (95%% CI %.3f to %.3f). The adjusted HR per one-point increase in ECOG score is %.3f (95%% CI %.3f to %.3f). These estimates describe associations in this cohort.</p>",
      cox_table$hazard_ratio[2], cox_table$lower_95[2], cox_table$upper_95[2],
      cox_table$hazard_ratio[3], cox_table$lower_95[3], cox_table$upper_95[3]),
    image_html("cox_forest_plot", "Hazard ratios and 95% confidence intervals; the vertical reference line is HR = 1."),
    "<h2>Proportional hazards diagnostics</h2>",
    "<p>The <code>cox.zph</code> score tests use scaled Schoenfeld residuals, the Kaplan-Meier time transform, and term-specific and global tests. Small p-values suggest a time-dependent coefficient. A coefficient that is constant over time should have an approximately horizontal smooth curve. Dotted curves show approximate uncertainty bands; the orange horizontal reference is the fitted constant coefficient.</p>",
    html_table(ph_display), paste0("<p>", ph_interpretation, "</p>"),
    image_html("schoenfeld_diagnostics", "Each panel shows scaled Schoenfeld residuals, the fitted coefficient trend, and approximate uncertainty bands."),
    "<h2>Functional form, residuals, and influence</h2>",
    "<p>For each numeric predictor, martingale residuals come from the model omitting that predictor while retaining the others. The age LOWESS trend and ECOG boxplots help assess whether a simple numeric effect is plausible; curvature suggests considering a spline or a categorical ECOG effect. These plots are exploratory rather than formal tests of linearity. The highest observed ECOG category is sparse, so its shape is especially uncertain.</p>",
    image_html("functional_form_diagnostics", "Orange marks show the age LOWESS smooth and ECOG group means."),
    "<p>Deviance residuals identify unusual survival outcomes, and standardized DFBETAs show the approximate influence of deleting each record on each coefficient, in coefficient standard-error units. Labels identify original dataset rows with extreme residuals or influence. These diagnostics flag records for review; no observations were removed on this basis.</p>",
    image_html("residual_influence_diagnostics", "Deviance residuals and standardized DFBETAs for the fitted model."),
    "<h2>Interpretation and reproducibility</h2>",
    "<p>Kaplan-Meier and log-rank comparisons are unadjusted; Cox estimates adjust for the included predictors. Inference assumes independent observations and non-informative censoring (conditional on included predictors for Cox regression). Complete-case analysis can introduce selection bias. A non-significant PH test does not establish all model assumptions, and these observational associations do not establish causality.</p>",
    "<p>Run <code>Rscript --vanilla survival_workflow.R</code> from the project directory, or supply a custom output directory as the first argument. All figures are available as PNG, PDF, and SVG. Numeric results are saved as CSV, fitted models as analysis_objects.rds, console summaries as analysis_summary.txt, and R/package versions as session_info.txt. This report embeds its figures and can be shared as a single HTML file.</p>",
    "<p>References: <a href='https://stat.ethz.ch/R-manual/R-devel/library/survival/html/lung.html'>lung dataset documentation</a>; <a href='https://stat.ethz.ch/R-manual/R-devel/library/survival/html/coxph.html'>coxph documentation</a>; <a href='https://stat.ethz.ch/R-manual/R-devel/library/survival/html/cox.zph.html'>cox.zph documentation</a>.</p>",
    "</body></html>"
  )
  writeLines(report, file.path(out, "report.html"), useBytes = TRUE)

  # Internal consistency checks guard against coding or extraction errors.
  stopifnot(fit$n == nrow(dat), fit$nevent == sum(dat$status),
    cohort$n[1] == cohort$events[1] + cohort$censored[1],
    sum(km$n.event) == sum(dat$status),
    all(cox_table$lower_95 <= cox_table$hazard_ratio),
    all(cox_table$upper_95 >= cox_table$hazard_ratio),
    isTRUE(all.equal(cox_table$hazard_ratio, exp(cox_table$coefficient))),
    nrow(ph_table) == 4L, "GLOBAL" %in% ph_table$term,
    all(ph_table$p_value >= 0 & ph_table$p_value <= 1),
    all(is.finite(coefficients)), all(is.finite(ph$table)))
  writeLines(c("PASS: valid complete-case data and event recoding",
    "PASS: cohort, Kaplan-Meier, and Cox counts agree",
    "PASS: finite estimates, valid HR/CI extraction, and all four PH tests",
    "PASS: workflow completed without a model or graphics error"),
    file.path(out, "validation.txt"))
  cat("\nPreprocessing audit\n")
  print(audit, row.names = FALSE)
  cat("\nCohort\n")
  print(cohort[, 1:4], row.names = FALSE)
  cat("\nLog-rank test\n")
  print(logrank_table, row.names = FALSE)
  cat("\nCox results\n")
  print(cox_table, row.names = FALSE)
  cat("\nProportional hazards tests\n")
  print(ph_table, row.names = FALSE)
  cat("\nResults saved to:", out, "\n")
  invisible(list(data = dat, km = km, logrank = logrank, cox = fit, ph = ph))
}

main()
