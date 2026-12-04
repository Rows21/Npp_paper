#!/usr/bin/env Rscript
# End-to-end survival analysis of survival::lung.
# Run: Rscript --vanilla run_survival_analysis.R [output_directory]
# Only the recommended R package 'survival' and base R are required.

main <- function() {
  if (!requireNamespace("survival", quietly = TRUE)) {
    stop("Package 'survival' is required. Install it with install.packages('survival').")
  }
  suppressPackageStartupMessages(library(survival))
  options(contrasts = c("contr.treatment", "contr.poly"), digits = 7)
  args <- commandArgs(trailingOnly = TRUE)
  out <- if (length(args)) args[[1L]] else "results"
  dirs <- file.path(out, c("data", "tables", "plots", "models"))
  invisible(lapply(dirs, dir.create, recursive = TRUE, showWarnings = FALSE))
  write_table <- function(x, name) {
    write.csv(x, file.path(out, "tables", paste0(name, ".csv")),
              row.names = FALSE, na = "")
  }
  fmt <- function(x, digits = 3) {
    ifelse(is.na(x), "Not estimable", formatC(x, format = "f", digits = digits))
  }
  p_fmt <- function(x) format.pval(x, digits = 4, eps = 0.0001)
  check <- function(ok, message) {
    if (!isTRUE(ok)) stop("Validation failed: ", message)
  }

  # 1. Load, filter original coding, then recode explicitly.
  raw <- survival::lung[, c("time", "status", "age", "sex", "ph.ecog")]
  complete <- complete.cases(raw)
  candidate <- raw[complete, , drop = FALSE]
  valid <- with(candidate, is.finite(time) & time > 0 &
                  status %in% c(1, 2) & sex %in% c(1, 2))
  dat <- candidate[valid, , drop = FALSE]
  source_rows <- as.integer(rownames(dat))
  dat$status <- as.integer(dat$status == 2)
  dat$sex <- factor(dat$sex, levels = c(1, 2), labels = c("Male", "Female"))
  rownames(dat) <- NULL
  check(nrow(dat) > 0 && all(complete.cases(dat)), "nonempty complete cohort")
  check(all(dat$time > 0) && all(dat$status %in% c(0L, 1L)), "time/event coding")
  check(identical(levels(dat$sex), c("Male", "Female")), "sex reference level")
  check(all(table(dat$sex) > 0), "both sex groups represented")
  check(all(is.finite(dat$age)) && all(is.finite(dat$ph.ecog)), "finite predictors")
  check(sum(dat$status) > 0, "at least one death")
  write.csv(dat, file.path(out, "data", "cleaned_lung.csv"), row.names = FALSE)

  flow <- data.frame(
    step = c("Original dataset", "Removed: missing required variable(s)",
             "Removed: invalid time/status/sex after complete-case filtering",
             "Cleaned analysis cohort"),
    n = c(nrow(raw), sum(!complete), sum(!valid), nrow(dat)))
  write_table(flow, "cleaning_flow")
  exclusions <- data.frame(source_row = seq_len(nrow(raw)),
                           reason = ifelse(complete, "Retained", "Missing required variable(s)"))
  exclusions$reason[which(complete)[!valid]] <- "Invalid time/status/sex"
  write_table(exclusions[exclusions$reason != "Retained", , drop = FALSE], "excluded_observations")
  counts <- function(d, label) data.frame(
    group = label, n = nrow(d), events = sum(d$status), censored = sum(d$status == 0))
  cohort <- do.call(rbind, c(list(counts(dat, "Overall")),
    lapply(levels(dat$sex), function(g) counts(dat[dat$sex == g, ], g))))
  write_table(cohort, "sample_summary")
  descriptives <- do.call(rbind, lapply(c("time", "age", "ph.ecog"), function(v) {
    x <- dat[[v]]
    data.frame(variable = v, n = length(x), mean = mean(x), sd = sd(x),
               min = min(x), q1 = unname(quantile(x, 0.25)), median = median(x),
               q3 = unname(quantile(x, 0.75)), max = max(x))
  }))
  write_table(descriptives, "descriptive_summary")
  ecog_counts <- as.data.frame(table(sex = dat$sex, ph.ecog = dat$ph.ecog))
  write_table(ecog_counts, "ecog_distribution")

  # 2. Kaplan-Meier estimates and nondirectional, two-group log-rank test.
  km <- survfit(Surv(time, status) ~ sex, data = dat,
                conf.int = 0.95, conf.type = "log-log", na.action = na.fail)
  logrank <- survdiff(Surv(time, status) ~ sex, data = dat,
                      rho = 0, na.action = na.fail)
  lr_df <- length(logrank$n) - 1L
  lr_p <- pchisq(logrank$chisq, df = lr_df, lower.tail = FALSE)
  lr_table <- data.frame(test = "Two-sided log-rank", chi_square = logrank$chisq,
                         df = lr_df, p_value = lr_p)
  write_table(lr_table, "logrank_test")
  km_table <- as.data.frame(summary(km)$table)
  medians <- data.frame(
    sex = sub("^sex=", "", rownames(km_table)),
    median_days = km_table$median,
    lower_95_days = km_table[["0.95LCL"]], upper_95_days = km_table[["0.95UCL"]])
  write_table(medians, "km_medians")
  km_all <- summary(km, censored = TRUE)
  write_table(data.frame(sex = sub("^sex=", "", as.character(km_all$strata)),
                         time_days = km_all$time, n_risk = km_all$n.risk,
                         n_event = km_all$n.event, n_censor = km_all$n.censor,
                         survival = km_all$surv, std_error = km_all$std.err,
                         lower_95 = km_all$lower, upper_95 = km_all$upper), "km_curves")
  landmark <- summary(km, times = c(90, 180, 365, 730), extend = FALSE)
  write_table(data.frame(sex = sub("^sex=", "", as.character(landmark$strata)),
                         time_days = landmark$time, n_risk = landmark$n.risk,
                         survival = landmark$surv, lower_95 = landmark$lower,
                         upper_95 = landmark$upper), "km_landmarks")

  # 3. Adjusted Cox model; Male reference; Efron handling of tied deaths.
  fit <- coxph(Surv(time, status) ~ age + sex + ph.ecog, data = dat,
               ties = "efron", x = TRUE, y = TRUE, model = TRUE,
               na.action = na.fail)
  fit_summary <- summary(fit)
  labels <- c("Age (per year)", "Female vs Male", "ECOG (per point)")
  cox_table <- data.frame(
    term = rownames(fit_summary$coefficients), contrast = labels,
    coefficient = fit_summary$coefficients[, "coef"],
    standard_error = fit_summary$coefficients[, "se(coef)"],
    hazard_ratio = fit_summary$conf.int[, "exp(coef)"],
    lower_95 = fit_summary$conf.int[, "lower .95"],
    upper_95 = fit_summary$conf.int[, "upper .95"],
    z_statistic = fit_summary$coefficients[, "z"],
    p_value = fit_summary$coefficients[, "Pr(>|z|)"], row.names = NULL)
  write_table(cox_table, "cox_results")

  # 4. PH tests, scaled Schoenfeld residuals, and exploratory diagnostics.
  zph <- cox.zph(fit, transform = "km", terms = TRUE, global = TRUE)
  ph_table <- data.frame(term = rownames(zph$table),
                         chi_square = zph$table[, "chisq"],
                         df = zph$table[, "df"], p_value = zph$table[, "p"],
                         row.names = NULL)
  write_table(ph_table, "ph_tests")
  write_table(data.frame(time_days = zph$time, transformed_time = zph$x,
                         zph$y, check.names = FALSE), "scaled_schoenfeld_residuals")
  deviance <- residuals(fit, type = "deviance")
  martingale <- residuals(fit, type = "martingale")
  dfbetas <- as.matrix(residuals(fit, type = "dfbetas"))
  colnames(dfbetas) <- names(coef(fit))
  influence <- apply(abs(dfbetas), 1L, max)
  threshold <- 2 / sqrt(nrow(dat))  # Exploratory flag only; never auto-exclude.
  residual_table <- data.frame(
    analysis_row = seq_len(nrow(dat)), source_row = source_rows,
    linear_predictor = fit$linear.predictors,
    martingale = as.numeric(martingale), deviance = as.numeric(deviance),
    max_abs_dfbetas = influence, influence_flag = influence > threshold,
    dfbetas, check.names = FALSE)
  write_table(residual_table, "residuals_and_influence")
  top_influence <- head(residual_table[order(-influence), ], 5)
  write_table(top_influence, "top_influence")
  # Omit each target predictor when examining its functional form.
  no_age <- coxph(Surv(time, status) ~ sex + ph.ecog, data = dat,
                  ties = "efron", na.action = na.fail)
  no_ecog <- coxph(Surv(time, status) ~ age + sex, data = dat,
                   ties = "efron", na.action = na.fail)

  # Publication/export artifacts: PNG for viewing and vector PDF for reuse.
  palette <- c("#2563A6", "#C05A35")
  save_plot <- function(name, draw, width = 10, height = 7) {
    for (extension in c("png", "pdf")) {
      path <- file.path(out, "plots", paste0(name, ".", extension))
      if (extension == "png") {
        png(path, width = width, height = height, units = "in", res = 180,
            bg = "white")
      } else {
        pdf(path, width = width, height = height, useDingbats = FALSE)
      }
      tryCatch(draw(), finally = dev.off())
    }
  }
  save_plot("kaplan_meier_by_sex", function() {
    layout(matrix(c(1, 2), ncol = 1), heights = c(4.8, 1.2))
    par(mar = c(4.1, 5, 3.5, 2), las = 1)
    plot(km, col = palette, lwd = 2.5, lty = c(1, 2),
         conf.int = FALSE, mark.time = TRUE, pch = 3, cex = 0.55,
         xlim = c(0, 1100), ylim = c(0, 1), xaxs = "i", yaxs = "i",
         xlab = "Follow-up time (days)", ylab = "Survival probability",
         main = "Kaplan-Meier survival by sex")
    strata_id <- rep(seq_along(km$strata), km$strata)
    for (i in seq_along(km$strata)) {
      idx <- which(strata_id == i)
      x <- c(0, km$time[idx])
      lower <- c(1, km$lower[idx])
      upper <- c(1, km$upper[idx])
      # Duplicate coordinates to retain the right-continuous step geometry.
      step_x <- rep(x, each = 2)[-1]
      step_lower <- head(rep(lower, each = 2), -1)
      step_upper <- head(rep(upper, each = 2), -1)
      polygon(c(step_x, rev(step_x)), c(step_lower, rev(step_upper)),
              col = adjustcolor(palette[i], alpha.f = 0.13), border = NA)
    }
    lines(km, col = palette, lwd = 2.5, lty = c(1, 2), conf.int = FALSE,
          mark.time = TRUE, pch = 3, cex = 0.55)
    legend("topright", legend = levels(dat$sex), col = palette,
           lty = c(1, 2), lwd = 2.5, bty = "n")
    mtext(paste0("95% log-log CIs; + censoring marks | Log-rank: chi-square = ",
                 fmt(logrank$chisq), ", df = 1, p = ", p_fmt(lr_p)),
          side = 3, line = 0.25, cex = 0.8)
    ticks <- seq(0, 1000, by = 200)
    par(mar = c(2.2, 5, 1, 2))
    plot(NA, xlim = c(0, 1100), ylim = c(0.5, 2.7), xaxs = "i",
         axes = FALSE, xlab = "", ylab = "")
    axis(1, at = ticks, cex.axis = 0.8)
    mtext("Number at risk", side = 3, adj = 0, line = -0.4, cex = 0.85)
    axis(2, at = c(2, 1), labels = levels(dat$sex), tick = FALSE,
         las = 1, cex.axis = 0.85)
    for (i in seq_along(levels(dat$sex))) {
      g <- levels(dat$sex)[i]
      nrisk <- vapply(ticks, function(t) sum(dat$sex == g & dat$time >= t), integer(1))
      text(ticks, 3 - i, labels = nrisk, col = palette[i], cex = 0.85, xpd = NA)
    }
  })
  save_plot("cox_forest", function() {
    layout(matrix(c(1, 2), nrow = 1), widths = c(3.8, 2.2))
    par(mar = c(5, 10, 4, 0.5), las = 1)
    yy <- rev(seq_len(nrow(cox_table)))
    plot(cox_table$hazard_ratio, yy, log = "x", pch = 19,
         col = "#2563A6", xlim = c(0.35, 2.2), ylim = c(0.5, 4),
         yaxt = "n", xlab = "Adjusted hazard ratio (log scale)", ylab = "",
         main = "Cox model", bty = "l")
    abline(v = 1, lty = 2, col = "grey55")
    segments(cox_table$lower_95, yy, cox_table$upper_95, yy, lwd = 2,
             col = "#2563A6")
    points(cox_table$hazard_ratio, yy, pch = 19, col = "#2563A6")
    axis(2, at = yy, labels = cox_table$contrast, tick = FALSE)
    par(mar = c(5, 0.2, 4, 1))
    plot.new()
    plot.window(xlim = c(0, 1), ylim = c(0.5, 4))
    text(0.05, 3.7, "HR (95% CI)", adj = 0, font = 2, cex = 0.9)
    text(0.98, 3.7, "p-value", adj = 1, font = 2, cex = 0.9)
    for (i in seq_len(nrow(cox_table))) {
      text(0.05, yy[i], sprintf("%.3f (%.3f-%.3f)", cox_table$hazard_ratio[i],
                               cox_table$lower_95[i], cox_table$upper_95[i]),
           adj = 0, cex = 0.9)
      text(0.98, yy[i], p_fmt(cox_table$p_value[i]), adj = 1, cex = 0.9)
    }
  }, width = 11, height = 5)
  save_plot("schoenfeld_diagnostics", function() {
    par(mfrow = c(1, 3), mar = c(5, 4.2, 3.3, 1), oma = c(2.2, 0, 2, 0))
    for (i in seq_len(ncol(zph$y))) {
      plot(zph, var = i, resid = TRUE, se = TRUE, df = 4,
           xlab = "Follow-up time (days)*", ylab = "Estimated coefficient over time")
      abline(h = coef(fit)[i], col = "#C05A35", lty = 2, lwd = 1.5)
      title(main = paste0(labels[i], "\nPH p = ", p_fmt(ph_table$p_value[i])), cex.main = 0.95)
    }
    mtext("Scaled Schoenfeld residuals: smooth with approximate 95% bands", outer = TRUE,
          side = 3, line = 0.3, cex = 1)
    mtext(paste0("*KM-transformed spacing; days labeled. Dashed line = fitted constant coefficient. Global p = ",
                 p_fmt(tail(ph_table$p_value, 1))), outer = TRUE, side = 1, line = 0.3, cex = 0.8)
  }, width = 13, height = 5)
  save_plot("residual_and_influence_diagnostics", function() {
    par(mfrow = c(2, 2), mar = c(4.5, 4.5, 3, 1), oma = c(1.5, 0, 0, 0))
    scatter <- function(x, y, xlab, ylab, title) {
      plot(x, y, pch = 16, cex = 0.65, col = adjustcolor("#2563A6", 0.5),
           xlab = xlab, ylab = ylab, main = title)
      abline(h = 0, col = "grey65", lty = 2)
      lines(lowess(x, y), col = "#C05A35", lwd = 2)
    }
    scatter(dat$age, residuals(no_age, type = "martingale"), "Age (years)",
            "Martingale residual (age omitted)", "Age functional form")
    ecog_resid <- residuals(no_ecog, type = "martingale")
    boxplot(ecog_resid ~ dat$ph.ecog, xlab = "Physician ECOG score",
            ylab = "Martingale residual (ECOG omitted)",
            main = "ECOG functional form", col = "#DAE7F3")
    abline(h = 0, col = "grey65", lty = 2)
    scatter(fit$linear.predictors, deviance, "Linear predictor", "Deviance residual",
            "Residual pattern / outliers")
    plot(seq_len(nrow(dat)), influence, pch = 16, cex = 0.6,
         col = ifelse(influence > threshold, "#C05A35", "#2563A6"),
         ylim = c(0, max(influence) * 1.12),
         xlab = "Analysis row", ylab = "Maximum absolute DFBETAS",
         main = "Influence on regression coefficients")
    abline(h = threshold, col = "#C05A35", lty = 2)
    top <- head(order(-influence), 3)
    text(top, influence[top], labels = top, pos = 3, cex = 0.75)
    mtext("Exploratory diagnostics; influence flags use 2/sqrt(n) and do not remove observations.",
          side = 1, outer = TRUE, line = 0.2, cex = 0.8)
  }, width = 11, height = 9)

  saveRDS(list(cleaned_data = dat, source_rows = source_rows,
               kaplan_meier = km, logrank = logrank, cox_model = fit,
               proportional_hazards = zph), file.path(out, "models", "analysis_objects.rds"))
  capture.output(sessionInfo(), file = file.path(out, "session_info.txt"))

  # Self-contained HTML report: embedded figures, no CDN or rendering packages.
  html_escape <- function(x) {
    x <- gsub("&", "&amp;", as.character(x), fixed = TRUE)
    x <- gsub("<", "&lt;", x, fixed = TRUE)
    gsub(">", "&gt;", x, fixed = TRUE)
  }
  html_table <- function(x) {
    header <- paste0("<th>", html_escape(names(x)), "</th>", collapse = "")
    rows <- apply(x, 1, function(r) paste0("<tr>",
      paste0("<td>", html_escape(r), "</td>", collapse = ""), "</tr>"))
    paste0("<table><thead><tr>", header, "</tr></thead><tbody>",
           paste(rows, collapse = "\n"), "</tbody></table>")
  }
  base64_encode <- function(path) {
    bytes <- as.integer(readBin(path, "raw", n = file.info(path)$size))
    padding <- (3L - length(bytes) %% 3L) %% 3L
    bytes <- c(bytes, rep(0L, padding))
    b <- matrix(bytes, ncol = 3, byrow = TRUE)
    idx <- cbind(b[, 1] %/% 4L,
                 (b[, 1] %% 4L) * 16L + b[, 2] %/% 16L,
                 (b[, 2] %% 16L) * 4L + b[, 3] %/% 64L,
                 b[, 3] %% 64L) + 1L
    alphabet <- strsplit("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/", "")[[1]]
    chars <- alphabet[as.vector(t(idx))]
    if (padding > 0L) chars[(length(chars) - padding + 1L):length(chars)] <- "="
    paste0(chars, collapse = "")
  }
  figure <- function(name, alt) paste0(
    '<figure><img alt="', alt, '" src="data:image/png;base64,',
    base64_encode(file.path(out, "plots", paste0(name, ".png"))),
    '"><figcaption>', alt, '</figcaption></figure>')

  ph_p <- ph_table$p_value[ph_table$term == "GLOBAL"]
  ph_interpretation <- if (ph_p < 0.05) {
    "The global test indicates evidence against proportional hazards at the 0.05 level. Interpret constant hazard ratios cautiously and investigate time-varying effects."
  } else {
    "The global test does not detect a departure from proportional hazards at the 0.05 level. This is not proof of proportional hazards; inspect the residual smooths and uncertainty bands."
  }
  individual_fail <- ph_table$term[ph_table$term != "GLOBAL" & ph_table$p_value < 0.05]
  term_interpretation <- if (length(individual_fail)) {
    paste0("Terms with PH p &lt; 0.05: ", paste(individual_fail, collapse = ", "), ".")
  } else "No individual term has a PH p-value below 0.05."
  model_display <- data.frame(
    Predictor = cox_table$contrast, Coefficient = fmt(cox_table$coefficient),
    HR = fmt(cox_table$hazard_ratio),
    `95% CI` = paste0(fmt(cox_table$lower_95), " to ", fmt(cox_table$upper_95)),
    `Wald p` = p_fmt(cox_table$p_value), check.names = FALSE)
  ph_display <- data.frame(Term = ph_table$term, `Chi-square` = fmt(ph_table$chi_square),
                            df = ph_table$df, `p-value` = p_fmt(ph_table$p_value),
                            check.names = FALSE)
  median_display <- data.frame(Sex = medians$sex, `Median days` = fmt(medians$median_days, 0),
    `95% CI (days)` = paste0(fmt(medians$lower_95_days, 0), " to ", fmt(medians$upper_95_days, 0)),
    check.names = FALSE)
  influence_display <- data.frame(
    `Analysis row` = top_influence$analysis_row,
    `Original row` = top_influence$source_row,
    `Deviance residual` = fmt(top_influence$deviance),
    `Max absolute DFBETAS` = fmt(top_influence$max_abs_dfbetas),
    check.names = FALSE)
  report <- c(
    '<!doctype html><html lang="en"><head><meta charset="utf-8">',
    '<meta name="viewport" content="width=device-width,initial-scale=1">',
    '<title>Lung survival analysis</title><style>',
    'body{font:16px/1.6 system-ui,sans-serif;color:#172b40;max-width:1120px;margin:40px auto;padding:0 24px}',
    'h1,h2{line-height:1.2}h2{margin-top:2em}table{border-collapse:collapse;margin:20px 0;font-variant-numeric:tabular-nums}',
    'td,th{padding:8px 16px;border-bottom:1px solid #d4dde5;text-align:left}th{background:#edf3f8}',
    'figure{margin:24px 0}img{max-width:100%;height:auto}figcaption{color:#536574;font-size:14px}',
    'code{background:#edf3f8;padding:2px 5px}.lead{font-size:18px}.note{padding:14px 18px;background:#edf3f8}',
    '@media print{body{margin:0;font-size:11pt}figure,table{break-inside:avoid}}</style></head><body>',
    '<h1>Survival analysis of the NCCTG lung dataset</h1>',
    sprintf('<p class="lead">%d patients, %d deaths, and %d censored observations. Female patients have a lower estimated hazard of death after adjustment for age and ECOG score.</p>',
            nrow(dat), sum(dat$status), sum(dat$status == 0)),
    paste0('<p>Executed with ', html_escape(R.version.string), '; survival ',
           packageVersion("survival"), '. All estimates below use the same cleaned cohort.</p>'),
    '<h2>Data preparation</h2>', html_table(flow), html_table(cohort),
    '<p>Only time, status, age, sex, and ph.ecog were retained. Rows with missing values in these variables were removed, followed by checks for positive time, original status in {1,2}, and original sex in {1,2}. Status was then recoded to 1 = death and 0 = censored; sex was made a factor with Male as reference. Time is measured in days and age in years. No imputation was performed.</p>',
    html_table(descriptives),
    '<h2>Kaplan-Meier survival and log-rank comparison</h2>',
    '<p>Curves use 95% pointwise log-log confidence intervals. Censoring is marked with crosses, and numbers at risk appear below the curves. Median survival confidence intervals are obtained by inverting the survival confidence bands.</p>',
    html_table(median_display),
    sprintf('<p>The two-sided log-rank test gives chi-square = %.4f (df = %d), p = %s. The chi-square upper tail supplies the nondirectional two-group test; its p-value is not doubled. This is an unadjusted comparison.</p>',
            logrank$chisq, lr_df, p_fmt(lr_p)),
    figure("kaplan_meier_by_sex", "Kaplan-Meier curves by sex with 95% confidence intervals and numbers at risk."),
    '<h2>Multivariable Cox proportional hazards model</h2>',
    '<p><code>Surv(time, status) ~ age + sex + ph.ecog</code>, with Efron handling of ties. Age and ECOG were modeled as numeric predictors, assuming linear effects on the log hazard. The sex contrast is Female versus Male. Intervals are 95% Wald intervals and p-values are two-sided Wald tests.</p>',
    html_table(model_display),
    sprintf('<p>Female versus Male: adjusted HR %s (95%% CI %s to %s). Each one-point increase in ECOG score has adjusted HR %s. Each additional year of age has adjusted HR %s.</p>',
            fmt(cox_table$hazard_ratio[2]), fmt(cox_table$lower_95[2]), fmt(cox_table$upper_95[2]),
            fmt(cox_table$hazard_ratio[3]), fmt(cox_table$hazard_ratio[1])),
    '<p>A hazard ratio compares instantaneous death rates among patients still at risk; it is not a ratio of survival probabilities or a causal treatment effect.</p>',
    figure("cox_forest", "Adjusted hazard ratios and 95% confidence intervals; the vertical reference is HR = 1."),
    '<h2>Proportional hazards diagnostics</h2>',
    '<p>Scaled Schoenfeld residuals were tested using <code>cox.zph</code> with the Kaplan-Meier time transformation, one test per model term, and a global score test. A horizontal coefficient function is consistent with proportional hazards.</p>',
    html_table(ph_display), paste0('<p class="note">', ph_interpretation, ' ', term_interpretation, '</p>'),
    '<p>The coefficient smooths show some time variation, especially for age and ECOG, and uncertainty increases late in follow-up. These visual patterns warrant caution even though the formal tests do not reach 0.05.</p>',
    figure("schoenfeld_diagnostics", "Scaled Schoenfeld residuals, fitted smooths, and approximate 95% uncertainty bands."),
    '<h2>Functional form, outliers, and influence</h2>',
    '<p>Martingale residuals from reduced models omitting age or ECOG provide exploratory checks of their functional form. Deviance residuals are plotted against the fitted linear predictor. Maximum absolute standardized DFBETAS summarizes the influence of each observation on any coefficient.</p>',
    sprintf('<p>The exploratory threshold 2/sqrt(n) = %.3f flags %d observations for review. Flags do not establish that a record is erroneous, and no observations were removed based on residuals. The most influential records are listed below using both analysis and original dataset row numbers.</p>',
            threshold, sum(influence > threshold)), html_table(influence_display),
    '<p>The age residual smooth shows a modest increasing pattern. ECOG residuals tend to increase from scores 0 to 2, but only one patient has score 3, so the equal increment assumption is difficult to assess at that extreme. Residual and influence plots identify observations for review rather than a reason for automatic exclusion.</p>',
    figure("residual_and_influence_diagnostics", "Exploratory functional form, deviance residual, and influence checks."),
    '<h2>Interpretation limits and reproducibility</h2>',
    '<p>Results are associations in patients with advanced lung cancer. Complete-case analysis can be biased if missingness is informative. Kaplan-Meier and Cox analyses assume independent censoring conditional on relevant grouping or covariates. Numeric ECOG imposes an equal log-hazard increment per point; sparse high scores limit assessment of that assumption. The exploratory diagnostic plots and formal PH tests should be considered together. Individual diagnostic p-values are not adjusted for multiple testing.</p>',
    '<p>Rerun <code>Rscript --vanilla run_survival_analysis.R</code> from the project folder, or supply an output directory as the first argument. The only package dependency is survival. This report embeds its figures and can be opened offline or copied on its own. CSV tables, standalone PNG/PDF figures, serialized model objects, a validation log, and session information are also saved under the output directory.</p>',
    '<h2>Package documentation</h2><ul>',
    '<li><a href="https://stat.ethz.ch/R-manual/R-devel/library/survival/html/lung.html">lung data dictionary</a></li>',
    '<li><a href="https://stat.ethz.ch/R-manual/R-devel/library/survival/html/survdiff.html">survdiff: log-rank testing</a></li>',
    '<li><a href="https://stat.ethz.ch/R-manual/R-devel/library/survival/html/cox.zph.html">cox.zph: proportional hazards diagnostics</a></li>',
    '</ul></body></html>')
  writeLines(report, file.path(out, "survival_report.html"), useBytes = TRUE)

  # Integration checks protect coding, cohort consistency, and saved artifacts.
  check(sum(cohort$events[1], cohort$censored[1]) == nrow(dat), "cohort event totals")
  check(sum(km$n) == nrow(dat) && fit$n == nrow(dat), "identical model cohorts")
  check(fit$nevent == sum(dat$status), "Cox event total")
  check(all(is.finite(cox_table$coefficient)), "finite model coefficients")
  check(all(cox_table$lower_95 <= cox_table$hazard_ratio &
              cox_table$hazard_ratio <= cox_table$upper_95), "hazard ratio confidence limits")
  check(all(ph_table$p_value >= 0 & ph_table$p_value <= 1), "valid PH test probabilities")
  check(all(km$surv >= 0 & km$surv <= 1), "valid survival probabilities")
  check(all(vapply(split(km$surv, rep(names(km$strata), km$strata)),
                   function(s) all(diff(s) <= 1e-12), logical(1))), "nonincreasing KM curves")
  csv_check <- read.csv(file.path(out, "data", "cleaned_lung.csv"))
  check(nrow(csv_check) == nrow(dat) && sum(csv_check$status) == sum(dat$status), "saved data round trip")
  plot_files <- list.files(file.path(out, "plots"), full.names = TRUE)
  check(length(plot_files) == 8 && all(file.info(plot_files)$size > 1000), "all eight plot artifacts")
  check(file.info(file.path(out, "survival_report.html"))$size > 10000, "HTML report generated")
  writeLines(c("PASS: complete-case filtering and explicit event/sex recoding",
               "PASS: cohort, KM, and Cox sample sizes and event totals agree",
               "PASS: finite coefficients and ordered confidence intervals",
               "PASS: PH p-values and monotone survival probabilities",
               "PASS: cleaned CSV round trip",
               "PASS: four PNGs, four PDFs, and self-contained HTML report"),
             file.path(out, "validation.txt"))

  transcript <- capture.output({
    cat("CLEANING FLOW\n"); print(flow, row.names = FALSE)
    cat("\nCOHORT SUMMARY\n"); print(cohort, row.names = FALSE)
    cat("\nKAPLAN-MEIER MEDIANS\n"); print(medians, row.names = FALSE)
    cat("\nTWO-SIDED LOG-RANK TEST\n"); print(lr_table, row.names = FALSE)
    cat("\nCOX MODEL\n"); print(fit_summary)
    cat("\nCOX COEFFICIENT TABLE\n"); print(cox_table, row.names = FALSE)
    cat("\nPROPORTIONAL HAZARDS TESTS (KM time transformation)\n"); print(zph)
    cat("\n", ph_interpretation, "\n", sep = "")
    cat("\nInfluence review flags:", sum(influence > threshold), "(no exclusions)\n")
    cat("\nAll integration checks passed.\n")
  })
  writeLines(transcript, file.path(out, "analysis_summary.txt"))
  cat(paste(transcript, collapse = "\n"), "\n")
  cat("\nReport:", normalizePath(file.path(out, "survival_report.html"), winslash = "/"), "\n")
}

main()
