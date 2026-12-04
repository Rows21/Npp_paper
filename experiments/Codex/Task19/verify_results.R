# Numerical and artifact checks after running survival_workflow.R.
# Run from the project folder: Rscript --vanilla verify_results.R
suppressPackageStartupMessages(library(survival))
objects <- readRDS("results/models/analysis_objects.rds")
dat <- objects$data
raw <- survival::lung
rows <- objects$original_row
coef_table <- read.csv("results/tables/cox_coefficients.csv")
ph_table <- read.csv("results/tables/proportional_hazards_tests.csv")
risk_table <- read.csv("results/tables/km_risk_table.csv")

# Confirm source-to-analysis mapping and established dataset counts.
stopifnot(nrow(raw) == 228L, nrow(dat) == 227L,
          sum(dat$status) == 164L, sum(dat$status == 0L) == 63L,
          identical(names(dat), c("time", "status", "age", "sex", "ph.ecog")),
          all(dat$status == as.integer(raw$status[rows] == 2L)),
          all(as.character(dat$sex) == ifelse(raw$sex[rows] == 1L, "Male", "Female")),
          all(dat$time == raw$time[rows]), all(dat$age == raw$age[rows]),
          all(dat$ph.ecog == raw$ph.ecog[rows]),
          !anyNA(dat), all(dat$time > 0), identical(levels(dat$sex), c("Male", "Female")))

# Reconstruct the log-rank statistic from event-time risk sets, including the
# hypergeometric variance correction for tied deaths.
observed_minus_expected <- 0
variance <- 0
for (t in sort(unique(dat$time[dat$status == 1L]))) {
  at_risk <- dat$time >= t
  deaths <- dat$time == t & dat$status == 1L
  n <- sum(at_risk)
  d <- sum(deaths)
  female_risk <- sum(at_risk & dat$sex == "Female")
  female_deaths <- sum(deaths & dat$sex == "Female")
  fraction <- female_risk / n
  observed_minus_expected <- observed_minus_expected + female_deaths - d * fraction
  if (n > 1L) variance <- variance + d * fraction * (1 - fraction) * (n - d) / (n - 1)
}
manual_log_rank <- observed_minus_expected^2 / variance
stopifnot(isTRUE(all.equal(manual_log_rank, unname(objects$log_rank$chisq), tolerance = 1e-10)))

# Check export precision, cohort consistency, and the PH global row.
stopifnot(objects$cox$n == nrow(dat), objects$cox$nevent == sum(dat$status),
          max(abs(coef_table$coefficient - coef(objects$cox))) < 1e-12,
          max(abs(coef_table$hazard_ratio - exp(coef_table$coefficient))) < 1e-12,
          all(coef_table$lower_95 < coef_table$hazard_ratio),
          all(coef_table$upper_95 > coef_table$hazard_ratio),
          ph_table$df[ph_table$term == "GLOBAL"] == 3L,
          nrow(objects$ph$y) == sum(dat$status))
for (i in seq_len(nrow(risk_table))) {
  expected <- sum(dat$sex == risk_table$sex[i] & dat$time >= risk_table$time_days[i])
  stopifnot(risk_table$n_risk[i] == expected)
}

# Confirm every KM curve stays in [0,1] and is nonincreasing.
for (s in levels(dat$sex)) {
  km <- survfit(Surv(time, status) ~ 1, data = dat[dat$sex == s, ])
  stopifnot(all(km$surv >= 0 & km$surv <= 1), all(diff(km$surv) <= 1e-12))
}
figures <- c("kaplan_meier_by_sex", "cox_forest", "schoenfeld_diagnostics",
             "residual_and_influence_diagnostics")
for (name in figures) {
  for (ext in c("png", "pdf")) {
    path <- file.path("results", "figures", paste0(name, ".", ext))
    stopifnot(file.exists(path), file.info(path)$size > 1000)
  }
}
html <- paste(readLines("results/survival_report.html", warn = FALSE), collapse = "\n")
stopifnot(length(gregexpr("data:image/png;base64,", html, fixed = TRUE)[[1]]) == 4L,
          grepl("</html>", html, fixed = TRUE))
message("PASS: source mapping, counts, log-rank reconstruction, coefficient exports, PH tests, risk tables, KM curves, and report artifacts.")
