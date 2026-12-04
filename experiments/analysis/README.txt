ANALYSIS SCRIPTS

These scripts produced the files in ../../data/. They are kept as a record of
how each result was computed. They wrote to intermediate working folders that
are not archived here, so most of them do not run unchanged in this layout.
The authoritative results are the files in ../../data/.

Script                          Produced
audit.py                        Node evidence and embedded tables extracted from the .npp archives (intermediate inputs)
analyze.py                      data/survival/*
analyze_end_to_end_times.py     data/timing/end_to_end_times.csv, time_summary.csv, time_ratios.csv, time_input_provenance.json
manual_node_metrics.py          Node inventories of the manual references (input to the graph measurements)
node_study.py                   data/classification/preprocessing_order_audit.csv, data/structure/equivalence_classes.csv
build_node_report.py            data/structure/training_invariants.csv
workflow_graph_measurements.py  data/structure/full_graph_metrics.csv, graph_metric_summary.csv, full_graph_generation_agreement.csv
verify_graph_measurements.py    Exact-GED and summary checks for the graph measurements
build_assets.py                 data/classification/accuracy_*, data/structure/core_*, graph_evaluation_protocol.json, workflow_source_manifest.json

Other files
plot_figure_05_duration.R   Rebuilds manuscript Figure 5 from data/timing/. Runs as is:
                              Rscript experiments/analysis/plot_figure_05_duration.R
                            Output goes to experiments/analysis/output/.
Graph_measurements.xlsx     Spreadsheet view of the Table 2 measurements and summary statistics.
task_prompts.txt            Task specifications supplied for the survival and classification tasks.
environment_versions.json   Python package versions used for the analysis.
