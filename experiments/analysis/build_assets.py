"""Build English publication assets from the existing, verified analysis outputs.

Run from the original workspace: .venv/Scripts/python.exe analysis/eis_latex_section/build_assets.py
No original workflows or user-supplied time records are modified.
"""
from pathlib import Path
import hashlib
import json
import shutil
import subprocess

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
SOURCE = ROOT / "analysis" / "graph_measurements_20261029"
for folder in ("tables", "figures", "data"):
    (HERE / folder).mkdir(exist_ok=True)

inputs = []
def track(path):
    inputs.append({"path": str(path.relative_to(ROOT)),
                   "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
    return path

graphs = pd.read_csv(track(SOURCE / "full_graph_metrics.csv"))
graph_summary = pd.read_csv(track(SOURCE / "graph_metric_summary.csv"))
times = pd.read_csv(track(SOURCE / "end_to_end_times.csv"))
time_summary = pd.read_csv(track(SOURCE / "time_summary.csv"))
accuracy = pd.read_csv(track(ROOT / "analysis/node_study_20261029/secondary_accuracy.csv"))
accuracy = accuracy[accuracy.run.str.fullmatch(r"Auto_2[0-9]")].copy()
assert len(accuracy) == 39
for _, row in accuracy.iterrows():
    path = ROOT / row.source
    assert hashlib.sha256(path.read_bytes()).hexdigest() == row.source_sha256
missing = list((ROOT / "reports/Task23").rglob("eval_catboost.csv"))
assert len(missing) == 1
raw = pd.read_csv(track(missing[0]))
value = float(raw.loc[raw.metric == "accuracy", "CatBoost"].iloc[0])
accuracy = pd.concat([accuracy, pd.DataFrame([{
    "run": "Auto_23", "dataset": "WDBC", "model": "CatBoost", "accuracy": value,
    "source": str(missing[0].relative_to(ROOT)),
    "source_sha256": hashlib.sha256(missing[0].read_bytes()).hexdigest(),
}])], ignore_index=True)
assert len(accuracy) == 40
assert not accuracy.duplicated(["run", "model"]).any()
assert accuracy.groupby("model").size().eq(10).all()
accuracy_summary = accuracy.groupby("model").accuracy.agg(n="count", mean="mean", SD="std")
accuracy_summary["SE"] = accuracy_summary.SD / np.sqrt(accuracy_summary.n)
accuracy_summary.to_csv(HERE / "data/accuracy_summary.csv")
accuracy[["run", "dataset", "model", "accuracy"]].to_csv(HERE / "data/accuracy_run_level.csv", index=False)
accuracy[["run", "model", "source", "source_sha256"]].to_json(
    HERE / "data/accuracy_source_manifest.json", orient="records", indent=2, force_ascii=True)
graphs.to_csv(HERE / "data/full_graph_metrics.csv", index=False)
graph_summary.to_csv(HERE / "data/graph_metric_summary.csv", index=False)
times[["family", "platform", "run_id", "trial", "seconds", "minutes"]].to_csv(
    HERE / "data/end_to_end_times.csv", index=False)
time_summary.drop(columns="mean_plus_minus_SE").to_csv(HERE / "data/time_summary.csv", index=False)
for filename in ("graph_evaluation_protocol.json", "verification_results.json",
                 "full_graph_generation_agreement.csv", "time_input_provenance.json"):
    shutil.copy2(track(SOURCE / filename), HERE / "data" / filename)
audit = ROOT / "analysis/node_study_20261029"
run_audit = pd.read_csv(track(audit / "run_inventory.csv"))
for _, rec in run_audit.iterrows():
    assert hashlib.sha256((ROOT / rec.source).read_bytes()).hexdigest() == rec.source_sha256
run_audit.drop(columns=["source"]).to_csv(HERE / "data/run_archive_audit.csv", index=False)
run_audit[["run", "source", "source_sha256"]].to_json(
    HERE / "data/workflow_source_manifest.json", orient="records", indent=2, force_ascii=True)
core = pd.read_csv(track(audit / "gt_comparison.csv"))
core[["run", "family", "ground_truth", "core_graph_isomorphic", "core_parameter_graph_isomorphic"]].to_csv(
    HERE / "data/core_reference_conformance.csv", index=False)
repeatability = pd.read_csv(track(audit / "pairwise_repeatability.csv"))
repeatability[["family", "run_a", "run_b", "core_graph_isomorphic", "core_parameter_graph_isomorphic"]].to_csv(
    HERE / "data/core_generation_repeatability.csv", index=False)
for filename in ("equivalence_classes.csv", "training_invariants.csv", "preprocessing_order_audit.csv"):
    shutil.copy2(track(audit / filename), HERE / "data" / filename)
survival = pd.read_csv(track(ROOT / "analysis/survival_harmonized.csv"))
survival.drop(columns="source").to_csv(HERE / "data/survival_harmonized.csv", index=False)
shutil.copy2(track(ROOT / "analysis/survival_agreement.csv"), HERE / "data/survival_agreement.csv")

def write_table(filename, caption, label, colspec, headings, rows, note):
    text = "\\begin{table}[tbp]\n\\centering\n"
    text += "\\tbl{" + caption + "}{%\n\\begin{tabular*}{\\textwidth}{@{\\extracolsep{\\fill}}" + colspec + "@{}}\n\\toprule\n"
    text += " & ".join(headings) + " \\\\\n\\midrule\n"
    text += "\n".join(" & ".join(row) + " \\\\" for row in rows)
    text += "\n\\bottomrule\n\\end{tabular*}}\n"
    text += "\\begin{tabnote}\n\\raggedright " + note + "\n\\end{tabnote}\n\\label{" + label + "}\n\\end{table}\n"
    (HERE / "tables" / filename).write_text(text, encoding="ascii")

metric_specs = [
    ("node_multiset_jaccard", "Node-label Jaccard", 4),
    ("directed_port_signature_jaccard", "Port-edge Jaccard", 4),
    ("reachability_signature_jaccard", "Reachability Jaccard", 4),
    ("labelled_GED", "Raw GED", 2),
    ("normalized_labelled_GED", "Normalised GED", 4),
]
rows = []
for key, label, digits in metric_specs:
    row = [label]
    for family in ("Survival", "Classification"):
        rec = graph_summary[(graph_summary.family == family) & (graph_summary.metric == key)].iloc[0]
        row.append(f"${rec['mean']:.{digits}f} \\pm {rec.SE:.{digits}f}$")
    rows.append(row)
write_table("graph_results.tex", "Complete-graph conformance to the manual reference.",
            "tab:npp-graph-results", "lcc", ["Measure", "Survival", "Classification"], rows,
            "Mean $\\pm$ SE across ten generated workflows per task. All manual nodes and port connections are retained. Higher Jaccard and lower GED indicate closer structural agreement.")
rows = []
for family in ("Survival", "Classification"):
    for platform in ("NPP", "Codex"):
        rec = time_summary[(time_summary.family == family) & (time_summary.platform == platform)].iloc[0]
        rows.append([family, platform, f"${rec.mean_minutes:.2f} \\pm {rec.SE_minutes:.2f}$",
                     f"{rec.median_minutes:.2f} [{rec.q25_minutes:.2f}, {rec.q75_minutes:.2f}]"])
write_table("time_results.tex", "Recorded end-to-end duration (minutes).", "tab:npp-time-results",
            "llcc", ["Task", "Method", "Mean $\\pm$ SE", "Median [IQR]"], rows,
            "Ten observations per task and method. IQR is presented as the 25th and 75th percentiles; task identifiers do not establish experimental pairing.")
rows = []
for model, label in [("RandomForest", "Random forest"), ("SVM", "Support vector machine"),
                     ("LogisticRegression", "Logistic regression"), ("CatBoost", "CatBoost")]:
    rec = accuracy_summary.loc[model]
    rows.append([label, str(int(rec.n)), f"${100 * rec['mean']:.2f} \\pm {100 * rec.SE:.2f}$"])
write_table("accuracy_results.tex", "Secondary outcome: archived classification test accuracy.",
            "tab:npp-accuracy-results", "lcc", ["Classifier", "$n$", "Accuracy (\\%)"], rows,
            "Mean $\\pm$ SE in percentage points across ten archived evaluation summaries per model. Zero SE indicates identical rounded saved values, not absence of predictive uncertainty. These are not replay-validated or verified leakage-free estimates.")

# Figures 5 and 6 are authored in R/ggplot2; keep the old point/SE exports as historical
# assets for the supplied manuscript, and rebuild the active figures separately.
subprocess.run(["Rscript", str(HERE / "plot_figure5.R")], check=True)
subprocess.run(["Rscript", str(HERE / "plot_figure6.R")], check=True)

(HERE / "data/build_provenance.json").write_text(json.dumps({
    "inputs": inputs,
    "accuracy_recovery": "Task23 CatBoost was present under eval_catboost.csv; the earlier extractor expected eval_cb.csv. All 40 model/run summaries are now represented.",
    "standard_error": "sample standard deviation (ddof=1) divided by sqrt(n), n=10",
    "source_rounding": "Accuracy SE uses the archived six-decimal values; no invented precision.",
}, indent=2), encoding="ascii")
print(accuracy_summary.to_string())
print("Built three tables, two vector PDF figures, PNG previews, and provenance records.")
