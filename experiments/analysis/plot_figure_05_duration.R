# Rebuild manuscript Figure 5: original points and mean +/- SE in ggplot2.
#   Rscript experiments/analysis/plot_figure_05_duration.R
# Reads data/timing/ and writes to experiments/analysis/output/.
# Reads all 40 archived durations. Only horizontal point positions are adjusted.

library(ggplot2)

file_arg <- grep("^--file=", commandArgs(trailingOnly = FALSE), value = TRUE)
sourced_file <- tryCatch(sys.frame(1)$ofile, error = function(e) NULL)
if (length(file_arg)) {
  script_dir <- dirname(normalizePath(sub("^--file=", "", file_arg[[1]])))
} else if (!is.null(sourced_file)) {
  script_dir <- dirname(normalizePath(sourced_file))
} else if (file.exists("plot_figure_05_duration.R")) {
  script_dir <- normalizePath(".")
} else {
  script_dir <- normalizePath("experiments/analysis")
}

timing_dir <- normalizePath(file.path(script_dir, "..", "..", "data", "timing"))
times <- read.csv(file.path(timing_dir, "end_to_end_times.csv"),
                  stringsAsFactors = FALSE, fileEncoding = "UTF-8-BOM")
task_order <- c("Survival", "Classification")
method_order <- c("NPP", "Codex")
times$family <- factor(times$family, levels = task_order)
times$platform <- factor(times$platform, levels = method_order)
stopifnot(nrow(times) == 40L, !anyNA(times$family), !anyNA(times$platform),
          !anyDuplicated(times[c("family", "platform", "run_id")]),
          all(table(times$family, times$platform) == 10L),
          all(is.finite(times$minutes)), all(times$minutes >= 0),
          max(abs(times$minutes - times$seconds / 60)) < 1e-12)

palette <- c(NPP = "#438C8B", Codex = "#BD7167")
times$group_x <- as.integer(times$family) +
  ifelse(times$platform == "NPP", -0.20, 0.20)
times$point_x <- times$group_x
groups <- split(seq_len(nrow(times)), interaction(times$family, times$platform))

pack_points <- function(values, dx = 0.014, dy = 1.4) {
  offsets <- numeric(length(values))
  placed <- integer()
  candidates <- c(0, as.vector(rbind(seq_len(10), -seq_len(10)))) * dx
  for (i in order(values, seq_along(values))) {
    for (candidate in candidates) {
      if (!length(placed) || all(
        ((candidate - offsets[placed]) / dx)^2 +
        ((values[[i]] - values[placed]) / dy)^2 >= 0.99
      )) {
        offsets[[i]] <- candidate
        break
      }
    }
    placed <- c(placed, i)
  }
  offsets
}
for (ids in groups) {
  times$point_x[ids] <- times$group_x[ids] + pack_points(times$minutes[ids])
}

summary_stats <- do.call(rbind, lapply(groups, function(ids) {
  values <- times$minutes[ids]
  avg <- mean(values)
  se <- sd(values) / sqrt(length(values))
  data.frame(
    family = as.character(times$family[ids[[1]]]),
    platform = as.character(times$platform[ids[[1]]]),
    n = length(values), mean = avg, SE = se,
    summary_x = times$group_x[ids[[1]]],
    lower = avg - se, upper = avg + se
  )
}))

figure <- ggplot(times, aes(x = group_x, y = minutes,
                            group = interaction(family, platform))) +
  geom_vline(xintercept = 1.5, colour = "#F0F2F4", linewidth = 0.35) +
  geom_point(aes(x = point_x, colour = platform), size = 1.65, alpha = 0.82) +
  geom_errorbar(data = summary_stats,
                 aes(x = summary_x, ymin = lower, ymax = upper),
                 inherit.aes = FALSE, width = 0.035, linewidth = 0.45,
                 colour = "#22282E", show.legend = FALSE) +
  geom_point(data = summary_stats, aes(x = summary_x, y = mean),
             inherit.aes = FALSE, shape = 15, size = 2.1,
             colour = "#22282E", show.legend = FALSE) +
  scale_colour_manual(values = palette, breaks = method_order) +
  scale_x_continuous(breaks = 1:2, labels = c("Survival analysis", "Classification"),
                     limits = c(0.48, 2.52), expand = expansion(mult = 0)) +
  scale_y_continuous(breaks = seq(0, 60, 10),
                     expand = expansion(mult = c(0, 0.035))) +
  coord_cartesian(ylim = c(0, 60)) +
  labs(x = NULL, y = "End-to-end duration (minutes)",
       caption = "Dots: individual runs  |  Black squares: mean +/- SE  |  n = 10 per group") +
  theme_minimal(base_size = 10, base_family = "sans") +
  theme(
    text = element_text(colour = "#303841"),
    panel.grid.minor = element_blank(),
    panel.grid.major.x = element_blank(),
    panel.grid.major.y = element_line(colour = "#E8ECEF", linewidth = 0.30),
    axis.text = element_text(colour = "#58636E", size = 9),
    axis.text.x = element_text(size = 9.5, margin = margin(t = 9)),
    axis.title.y = element_text(size = 9.5, margin = margin(r = 9)),
    axis.ticks.y = element_blank(),
    axis.line.x = element_line(colour = "#BAC2C8", linewidth = 0.32),
    legend.position = "top", legend.justification = "right",
    legend.title = element_blank(), legend.text = element_text(size = 9.5),
    legend.key.width = grid::unit(13, "pt"),
    legend.margin = margin(0, 0, 7, 0),
    plot.margin = margin(7, 11, 7, 8),
    plot.caption = element_text(size = 8, colour = "#75808A", hjust = 0,
                               margin = margin(t = 12)),
    plot.background = element_rect(fill = "white", colour = NA)
  )

# Check the plotted point values and mean/SE against the same run-level data
# and the summary used by Table 2, including the original 53.45-minute maximum.
built <- ggplot_build(figure)
points <- built$data[[2]]
error_bars <- built$data[[3]]
means <- built$data[[4]]
stopifnot(nrow(error_bars) == 4L, nrow(means) == 4L, nrow(points) == 40L,
          isTRUE(all.equal(sort(points$y), sort(times$minutes))),
          abs(max(points$y) - 53.45) < 1e-12)
summary <- read.csv(file.path(timing_dir, "time_summary.csv"),
                    stringsAsFactors = FALSE, fileEncoding = "UTF-8-BOM")
for (ids in groups) {
  values <- times$minutes[ids]
  centre <- times$group_x[ids[[1]]]
  bar <- error_bars[abs(error_bars$x - centre) < 1e-12, ]
  marker <- means[abs(means$x - centre) < 1e-12, ]
  avg <- mean(values)
  se <- sd(values) / sqrt(length(values))
  reference <- summary[
    summary$family == as.character(times$family[ids[[1]]]) &
      summary$platform == as.character(times$platform[ids[[1]]]), ]
  stopifnot(nrow(bar) == 1L, nrow(marker) == 1L,
            abs(marker$y - avg) < 1e-12,
            abs(bar$ymin - (avg - se)) < 1e-12,
            abs(bar$ymax - (avg + se)) < 1e-12,
            nrow(reference) == 1L, reference$n == length(values),
            abs(reference$mean_minutes - avg) < 1e-12,
            abs(reference$SE_minutes - se) < 1e-12)
}

output_dir <- file.path(script_dir, "output")
dir.create(output_dir, recursive = TRUE, showWarnings = FALSE)
stem <- file.path(output_dir, "end_to_end_duration_errorbar")
ggsave(paste0(stem, ".pdf"), plot = figure, device = grDevices::pdf,
       width = 7.2, height = 3.55, units = "in", bg = "white",
       useDingbats = FALSE)
png_device <- if (requireNamespace("ragg", quietly = TRUE)) ragg::agg_png else "png"
ggsave(paste0(stem, ".png"), plot = figure, device = png_device,
       width = 7.2, height = 3.55, units = "in", dpi = 300, bg = "white")
if (requireNamespace("svglite", quietly = TRUE)) {
  ggsave(paste0(stem, ".svg"), plot = figure, device = svglite::svglite,
         width = 7.2, height = 3.55, units = "in", bg = "white")
}
message("Figure 5 exported: 40 durations, 4 verified means +/- SE, shared 0-60 minute scale.")
