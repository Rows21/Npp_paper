# NppStudio manuscript data

This repository accompanies *NppStudio: A Low-Code Workflow Platform with Model Context Protocol Integration*, a manuscript prepared for *Enterprise Information Systems*. The index below follows the 4 December 2026 manuscript.

The evaluation covers survival analysis using the `lung` dataset from R's `survival` package and four-classifier optimisation using Wisconsin Diagnostic Breast Cancer (WDBC). For each task, the archive contains ten NppStudio-generated workflows, ten Codex implementations and one manually constructed NppStudio reference. OCR reporting and KEGG BRITE are illustrative workflows in Appendices A and B.

## Find the results

| Manuscript item | Repository files |
| --- | --- |
| Table 1, p. 10. Classification test accuracy | [40 model-by-run records](data/classification/accuracy_run_level.csv), [model summaries](data/classification/accuracy_summary.csv), [original evaluation CSV index](data/classification/accuracy_source_manifest.json), [normalisation placement audit](data/classification/preprocessing_order_audit.csv) |
| Table 2, p. 11. Complete-graph conformance | [20 workflow records](data/structure/full_graph_metrics.csv), [metric summaries](data/structure/graph_metric_summary.csv), [graph evaluation protocol](data/structure/graph_evaluation_protocol.json) |
| Figure 4, p. 10. Workflow comparison | [Manuscript artwork](figures/figure_04_workflow_comparison.pdf), [manual survival canvas](experiments/Task1_NPPManual/pic.svg), [manual classification canvas](experiments/Task2_NPPManual/pic.svg), [Task17](experiments/Node%20generation%20pictures/Task17.png), [Task25](experiments/Node%20generation%20pictures/Task25.png) |
| Figure 5, p. 11. End-to-end duration | [Manuscript artwork](figures/figure_05_end_to_end_duration.pdf), [40 duration records](data/timing/end_to_end_times.csv), [group summaries](data/timing/time_summary.csv), [NPP/Codex ratios](data/timing/time_ratios.csv), [original timing workbook](data/timing/End_to_end_time_template.xlsx), [plot source](experiments/analysis/plot_figure_05_duration.R) |
| Survival agreement, §3.3 | [Harmonised estimates](data/survival/survival_harmonized.csv), [pairwise comparison](data/survival/survival_agreement.csv), [cohort checks](data/survival/survival_cohorts.csv) |
| Appendices A and B, pp. 14–15 | [A.1 OCR workflow](figures/figure_A1_ocr_canvas.pdf), [A.2 OCR output](figures/figure_A2_ocr_output.pdf), [B.1 KEGG workflow](figures/figure_B1_kegg_canvas.pdf), [B.2 KEGG output](figures/figure_B2_kegg_output.pdf) |

[All nine figure files](figures/) preserve the artwork embedded in the dated PDF.

## Datasets for the two evaluated examples

| Evaluated example and dataset | Download or load it | Input used in the study |
| --- | --- | --- |
| **Survival analysis** — NCCTG lung cancer data | Install the R package with `install.packages("survival")` and load `survival::lung`. The package includes the dataset. [CRAN package](https://cran.r-project.org/package=survival) · [Dataset documentation](https://stat.ethz.ch/R-manual/R-devel/library/survival/html/lung.html) | The survival workflows used the `lung` sample. The reported analysis cohort contains 227 observations after filtering. [Archived analysis input](experiments/Codex/Task10/survival_results/cleaned_lung.csv) |
| **Classification** — Wisconsin Diagnostic Breast Cancer (WDBC) | Install `scikit-learn` and `pandas`, then run `from sklearn.datasets import load_breast_cancer` and `load_breast_cancer(as_frame=True)`. UCI also offers the original `wdbc.data` file through its Download button. [scikit-learn loader](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_breast_cancer.html) · [UCI dataset, CC BY 4.0](https://archive.ics.uci.edu/dataset/17/breast%2Bcancer%2Bwisconsin%2Bdiagnostic) | The generated classification runs use 569 observations and 30 features. The archived export recodes the scikit-learn target as `1` for malignant and `0` for benign. [Archived WDBC CSV](experiments/reports/Task23/MultiClassifier_Benchmark/data/wdbc.csv) |

The accuracy summaries, workflow graph measurements and survival comparisons were produced by analysing the archived runs. The timings were recorded during the experiments.

## Archived experiments

- [`experiments/reports/`](experiments/reports/) holds the twenty generated `.npp` workflow archives and their tabular results, reports and diagnostics. Task10–Task19 are survival runs, and Task20–Task29 are classification runs. The structural archive uses the corresponding `Auto_10`–`Auto_29` identifiers.
- [`experiments/Codex/`](experiments/Codex/) holds the twenty Codex implementations, run-specific dependency files and saved outputs.
- [`experiments/Task1_NPPManual/`](experiments/Task1_NPPManual/) and [`experiments/Task2_NPPManual/`](experiments/Task2_NPPManual/) hold the two manual NppStudio references. [`experiments/TASK1GT/`](experiments/TASK1GT/) and [`experiments/TASK2GT/`](experiments/TASK2GT/) hold the associated code baselines and additional results. The manual classification workflow uses NppStudio’s bundled `BreastCancer` sample (Wisconsin Original) for the structural comparison in Table 2. [Wisconsin Original source and download](https://archive.ics.uci.edu/dataset/15/breast)
- [`experiments/analysis/`](experiments/analysis/) holds the analysis scripts that produced `data/`, the task prompts and the Figure 5 plot source. Its [README](experiments/analysis/README.txt) maps each script to the files it produced. Intermediate working folders are not archived, so the scripts document the computation rather than run unchanged; the files in `data/` are authoritative.

Archived manifests report paths relative to `experiments/`. Some use Windows separators, which can be read as `/` on macOS and Linux. The archive retains the original task folder names for traceability. Local runtime environments, caches, duplicate ZIP bundles and separately serialised model files are omitted.

## Reading and checking the data

`accuracy` is a proportion. Multiply it by 100 for the percentage in Table 1. Table 2 reports mean and sample standard error over ten workflows per task. Timing records include both the recorded seconds and the minutes used in the figure. The original workbook and CSV provenance preserve the scope of the recorded times. Task IDs identify entries in the archive, and the timing comparison is descriptive.

The [ggplot2 source](experiments/analysis/plot_figure_05_duration.R) regenerates Figure 5 from `data/timing/`. The [graph measurements workbook](experiments/analysis/Graph_measurements.xlsx) also provides a spreadsheet view of the individual measurements and summary statistics.

The archived evaluation uses saved workflow states and outputs. The classification preprocessing audit records the placement of normalisation relative to the train–test split. Review its fitting scope when interpreting the archived test accuracy. NppStudio application source is maintained in a separate repository. [NppHub/NppStudio](https://github.com/NppHub/NppStudio)

## Publication and reuse

*Enterprise Information Systems* is a Taylor & Francis Open Select journal. The journal offers subscription and open access publication routes. Open access EIS articles have appeared under **CC BY 4.0** and **CC BY-NC-ND 4.0**. The applicable license for this manuscript follows the signed publishing agreement. [EIS journal information](https://www.tandfonline.com/journals/teis20/about-this-journal) · [Taylor & Francis publishing agreements](https://authorservices.taylorandfrancis.com/publishing-your-research/moving-through-production/copyright-for-journal-authors/) · [EIS CC BY example](https://doi.org/10.1080/17517575.2025.2588753) · [EIS CC BY-NC-ND example](https://doi.org/10.1080/17517575.2024.2330084)
