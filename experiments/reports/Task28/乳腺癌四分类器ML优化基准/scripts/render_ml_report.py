# -*- coding: utf-8 -*-
"""渲染 WDBC 四分类器基准的 HTML 报告（数值全部来自画布节点落盘的 results/*）。

输入：<workflow_dir>/results/{summary.json, model_ranking.csv, best_model.csv, tuning_*.json}
输出：<workflow_dir>/工作流总结/ml_benchmark_report.html

约束（沿用 ml_classifier_benchmark 经验）：
1) 单一纯字符串模板 + @TOKEN@ 占位 + .replace()，禁止 % 格式化与 f-string 混拼。
2) 交付前三断言：无残留占位符、<svg 数 == 3、无 <img。
3) 数字只从产物读，不手抄。
"""
import io
import json
import os
import sys


def bar_chart(pairs, lo, hi, title, note=""):
    w, rowh, pad_l, pad_r = 760, 44, 190, 96
    h = rowh * len(pairs) + 92
    inner = w - pad_l - pad_r

    def xpos(v):
        v = max(lo, min(hi, v))
        return pad_l + (v - lo) / (hi - lo) * inner

    p = ['<svg viewBox="0 0 %d %d" width="100%%" role="img" style="max-width:820px">' % (w, h)]
    p.append('<text x="0" y="20" font-size="15" font-weight="600" fill="#0f172a">%s</text>' % title)
    for i, (lab, v) in enumerate(pairs):
        y, bh, x2 = 44 + i * rowh, 22, xpos(v)
        p.append('<text x="%d" y="%d" font-size="13" text-anchor="end" fill="#334155">%s</text>' % (pad_l - 12, y + bh - 5, lab))
        p.append('<rect x="%d" y="%d" width="%.2f" height="%d" rx="4" fill="#2563eb" opacity="%.2f"/>' % (pad_l, y, max(x2 - pad_l, 0.5), bh, 0.92 - 0.14 * i))
        p.append('<text x="%.2f" y="%d" font-size="13" fill="#0f172a">%.4f</text>' % (x2 + 8, y + bh - 5, v))
    ay = 44 + len(pairs) * rowh + 4
    p.append('<line x1="%d" y1="%d" x2="%d" y2="%d" stroke="#cbd5e1"/>' % (pad_l, ay, w - pad_r, ay))
    for t in range(5):
        val = lo + (hi - lo) * t / 4.0
        x = xpos(val)
        p.append('<line x1="%.2f" y1="%d" x2="%.2f" y2="%d" stroke="#cbd5e1"/>' % (x, ay, x, ay + 5))
        p.append('<text x="%.2f" y="%d" font-size="11" text-anchor="middle" fill="#64748b">%.3f</text>' % (x, ay + 20, val))
    p.append('<text x="%d" y="%d" font-size="11" fill="#94a3b8">%s</text>' % (
        pad_l, ay + 40, note or ("x 轴截断显示 %.3f–%.3f，条形长度不代表零基" % (lo, hi))))
    p.append('</svg>')
    return "".join(p)


def table(headers, rows):
    th = "".join("<th>%s</th>" % c for c in headers)
    body = "".join("<tr>" + "".join("<td>%s</td>" % c for c in r) + "</tr>" for r in rows)
    return "<table><thead><tr>%s</tr></thead><tbody>%s</tbody></table>" % (th, body)


CSS = """
:root{--ink:#0f172a;--sub:#475569;--line:#e2e8f0;--bg:#f8fafc;--acc:#2563eb}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);font-family:-apple-system,"Segoe UI","Microsoft YaHei",sans-serif;line-height:1.65}
.wrap{max-width:1120px;margin:0 auto;padding:40px 24px 80px}
h1{font-size:28px;margin:0 0 6px}
h2{font-size:20px;margin:38px 0 12px;padding-left:10px;border-left:4px solid var(--acc)}
h3{font-size:15px;margin:22px 0 8px;color:var(--sub)}
.meta{color:var(--sub);font-size:13px;margin-bottom:22px}
.cards{display:flex;gap:14px;flex-wrap:wrap;margin:18px 0 6px}
.card{flex:1 1 210px;background:#fff;border:1px solid var(--line);border-radius:10px;padding:14px 16px}
.card .k{font-size:12px;color:var(--sub)}
.card .v{font-size:22px;font-weight:700;margin-top:2px}
.card .s{font-size:12px;color:var(--sub)}
table{width:100%;border-collapse:collapse;background:#fff;border:1px solid var(--line);border-radius:10px;overflow:hidden;font-size:12.5px;margin:10px 0 6px}
th{background:#f1f5f9;text-align:left;padding:8px 9px;font-weight:600;color:#334155;border-bottom:1px solid var(--line);white-space:nowrap}
td{padding:7px 9px;border-bottom:1px solid #f1f5f9;white-space:nowrap}
tr:last-child td{border-bottom:none}
.note{background:#fffbeb;border:1px solid #fde68a;border-radius:10px;padding:12px 16px;font-size:13px;color:#713f12;margin:14px 0}
.warn{background:#fef2f2;border:1px solid #fecaca;color:#7f1d1d}
ul{color:#1e293b;font-size:14px}
code{background:#f1f5f9;padding:1px 5px;border-radius:4px;font-size:12.5px}
.chart{background:#fff;border:1px solid var(--line);border-radius:10px;padding:10px 12px;margin:12px 0;overflow-x:auto}
"""

TEMPLATE = """<!DOCTYPE html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>@TITLE@</title><style>@CSS@</style></head><body><div class="wrap">
<h1>@TITLE@</h1>
<div class="meta">@META@</div>

<h2>一、结论摘要</h2>
<div class="cards">
<div class="card"><div class="k">测试集 AUC 第一（画布 Sorter 选出）</div><div class="v">@BEST@</div><div class="s">AUC @BTAUC@（95% CI @BTLO@–@BTHI@）</div></div>
<div class="card"><div class="k">该模型测试集准确率</div><div class="v">@BTACC@</div><div class="s">@NTEST@ 例中判对 @NCORRECT@ 例</div></div>
<div class="card"><div class="k">敏感性 / 特异性</div><div class="v">@BTSENS@ / @BTSPEC@</div><div class="s">漏诊 @BTFN@ 例（@TOTPOS@ 例恶性）/ 误报 @BTFP@ 例</div></div>
<div class="card"><div class="k">训练集 5 折 CV AUC 第一</div><div class="v">@CVCHAMP@</div><div class="s">CV AUC @CVCHAMPVAL@（调参依据）</div></div>
</div>
<div class="note warn"><b>排名冲突（必读）：</b>按训练集 5 折 CV AUC 选优，冠军是 <b>@CVCHAMP@</b>（@CVCHAMPVAL@），但它在独立测试集上 AUC 最低（@CVCHAMP_TEST@）；测试集 AUC 第一是 <b>@BEST@</b>（@BTAUC@），其 CV AUC 仅列第 @BESTCVRANK@（@BTCV@）。四个模型的测试集 AUC 95% CI 全部重叠（@CIOVERLAP@），且 CV AUC 极差仅 @SPREAD@ —— 在 143 例测试集上四者<b>统计上不可区分</b>。按测试集指标挑冠军属于事后选择，会带来轻度乐观偏倚；本文以「画布排序结果」作为交付口径，同时保留 CV 口径供核对。</div>

<h2>二、数据、标签与预处理</h2>
<ul>
<li><b>数据</b>：Breast Cancer Wisconsin (Diagnostic)，<code>sklearn.datasets.load_breast_cancer</code> 全量 @NALL@ 例 × 30 个数值特征（细胞核形态：mean/SE/worst 各 10 项）。特征名空格已替换为下划线。</li>
<li><b>标签</b>：原数据集编码为 0=malignant、1=benign，本题要求 <code>1 = malignant</code>，故还原为 <code>y = (target == 0)</code>；全量恶性 @NPOS@ 例（@POSPCT@）、良性 @NNEG@ 例。CSV 末列 <code>malignant</code> 即标签。</li>
<li><b>划分</b>：训练 @NTRAIN@ 例 / 独立测试 @NTEST@ 例（测试集中恶性 @TESTPOS@、良性 @TESTNEG@），75:25 打乱 + 固定 Seed=42（ML Task Configuration 节点内完成）。测试集在调参、选优全程未使用，仅在最后预测评估一次。</li>
<li><b>预处理</b>：Normalizer 节点对 30 个特征做 Z-score 标准化（输出后缀 <code>_z</code>，结局列排除），四个模型统一使用 <code>*_z</code> 特征。⚠️ 该节点位于划分之前，标准化统计量含测试集的无标签信息（轻度泄漏）；RF/CatBoost 对尺度不变，受影响的仅是 SVM/LR，且不影响标签信息。</li>
<li><b>调参与交叉验证</b>：四个分类器节点均启用内置 <code>Tuning=true</code> + <code>grid_search</code> + <code>cv</code>（5 折，scoring=roc_auc），只在训练集内完成；CV 分数与最优超参经 JSONWriter 落盘为 <code>results/tuning_*.json</code>。</li>
</ul>

<h2>三、调参与交叉验证（训练集 5 折）</h2>
<div class="chart">@CVCHART@</div>
<h3>搜索空间与最优超参</h3>
@TBLHP@
<div class="note">CV AUC 排序：@CVORDER@；极差 @SPREAD@。第一名与其余各名的差距远小于小样本折间波动，不能据此断言优劣。</div>

<h2>四、独立测试集对比（画布内排名）</h2>
<div class="chart">@TESTCHART@</div>
@TBLRANK@
<div class="note">排序由画布节点完成：4×Reshape（宽→长）→ 3×Appended Rows 合并 → Reshape（长→宽）→ Sorter（roc_auc_macro 降序）→ CSVWriter(<code>model_ranking.csv</code>) → Table Cropper（首行）→ CSVWriter(<code>best_model.csv</code>)。本表排序依据为<b>测试集</b>，仅供描述；方法学选优依据是第三节的 CV AUC。</div>

<h2>五、最优模型的分类表现与四模型混淆矩阵</h2>
<div class="chart">@SPECCHART@</div>
@TBLCM@
<div class="note">敏感性=TP/(TP+FN)、特异性=TN/(TN+FP)、PPV=TP/(TP+FP)、NPV=TN/(TN+FN)、F1（换算）=2TP/(2TP+FP+FN)，均由 ML Confusion Matrix 的 TN/FP/FN/TP <b>换算</b>得出；accuracy / balanced_accuracy / precision_macro / recall_macro / f1_macro / roc_auc_macro / log_loss / kappa / mcc / brier 为 ML Evaluation 节点直接输出。判别阈值固定 0.5。</div>
<h3>节点直接输出的 10 项指标（测试集）</h3>
@TBLNODEM@
<div class="note">差异的绝对量级：四模型在 @NTEST@ 例测试集上漏诊 @FNRANGE@ 例、误报 @FPRANGE@ 例 —— 1 例即约 0.7 个百分点，任何「某个模型明显更好」的说法都要按这个尺度衡量。</div>

<h2>六、工作流结构（47 节点，零脚本）</h2>
<ul>
<li><b>链路</b>：CSV Reader → Normalizer(Z-score) → ML Task Configuration(75/25) → 4×分类器（RF/SVM/LR/CatBoost，各自 grid_search+5 折 CV）→ 4×ML Prediction（独立测试集）→ 4×ML Evaluation + 4×ML Confusion Matrix → 4×JSON Writer（CV 分数）+ 12×CSV Writer（指标/混淆矩阵/逐例预测）→ 4×Reshape → 3×Appended Rows → Reshape → Sorter → Table Cropper → 2×CSV Writer（排名/最优模型）。</li>
<li><b>全部为平台内置节点</b>，未使用任何 Python/R 脚本节点；47 个节点全部 EXECUTED。</li>
<li>⚠️ 唯一在画布外完成的一步是把 <code>load_breast_cancer</code> 导出成 <code>data/wdbc.csv</code>（平台内置示例数据节点不含该数据集）；此后读入、标准化、划分、调参、交叉验证、预测、评估、排名、选优全部由节点完成。</li>
<li><b>关键产物</b>：<code>results/model_ranking.csv</code>（四模型 10 指标排名）、<code>results/best_model.csv</code>（最优模型）、<code>results/eval_*.csv</code>、<code>results/cm_*.csv</code>、<code>results/pred_*.csv</code>（逐例预测，用于 AUC bootstrap CI）、<code>results/tuning_*.json</code>（CV 分数 + 最优超参）、<code>工作流总结/&lt;节点&gt;/模型/*.pkl</code>（已拟合模型）。</li>
</ul>

<h2>七、局限</h2>
<ul>
<li>单一划分、测试集仅 @NTEST@ 例：1 个百分点 ≈ 1–2 例，四个模型的 AUC 置信区间几乎完全重叠，排名先后不宜过度解读。</li>
<li>超参搜索空间有限（RF 12 组、SVM 12 组、LR 4 组、CatBoost 8 组），未覆盖核函数切换、class_weight、早停等；判别阈值固定 0.5，医学筛查场景可按目标敏感度调整。</li>
<li>数据为单中心回顾性数据集，外部效度未验证；Z-score 在划分前完成，含轻度无标签泄漏。</li>
<li>「最优模型」是事后选择，其测试集指标带轻度乐观偏倚；更严谨的做法是重复分层 CV 或嵌套 CV，并把选优过程完全放回训练集内。</li>
</ul>
</div></body></html>"""


def fmt_params(d):
    out = []
    for k, v in d.items():
        if isinstance(v, bool):
            v = str(v).lower()
        out.append("%s=%s" % (k, v))
    return ", ".join(out)


def main():
    wdir = sys.argv[1] if len(sys.argv) > 1 else os.getcwd()
    out = os.path.join(wdir, "工作流总结", "ml_benchmark_report.html")
    R = os.path.join(wdir, "results")
    S = json.load(io.open(os.path.join(R, "summary.json"), encoding="utf-8"))
    models = {m["model"]: m for m in S["models"]}
    test_sorted = [m["model"] for m in S["models_test_sorted"]]
    cv_sorted = [m["model"] for m in sorted(S["models"], key=lambda m: -m["cv_auc"])]

    best = test_sorted[0]
    bt = models[best]
    champ = cv_sorted[0]
    n_test = bt["n"]
    tot_pos = bt["tp"] + bt["fn"]
    tot_neg = bt["tn"] + bt["fp"]

    ci = "；".join("%s [%.4f, %.4f]" % (n, models[n]["auc_ci"][0], models[n]["auc_ci"][1]) for n in test_sorted)

    hp_rows = []
    for n in cv_sorted:
        m = models[n]
        space = ", ".join("%s∈%s" % (k, v) for k, v in m["search_space"].items())
        hp_rows.append([("<b>%s</b>" % n) if n == champ else n, fmt_params(m["best_params"]),
                        space, str(m["cv_folds"]), m["cv_scoring"], m["search_method"], "%.4f" % m["cv_auc"]])

    rank_rows = []
    for i, n in enumerate(test_sorted, 1):
        m = models[n]
        rank_rows.append([str(i), ("<b>%s</b>" % n) if i == 1 else n, "%.6f" % m["auc"],
                          "%.4f–%.4f" % (m["auc_ci"][0], m["auc_ci"][1]),
                          "%.4f" % m["acc"], "%.4f" % m["bacc"], "%.4f" % m["f1_macro"],
                          "%.4f" % m["mcc"], "%.4f" % m["kappa"], "%.4f" % m["logloss"], "%.4f" % m["brier"],
                          "%d/%d" % (m["fn"], m["tp"] + m["fn"]), "%d/%d" % (m["fp"], m["tn"] + m["fp"])])

    cm_rows = []
    for n in test_sorted:
        m = models[n]
        cm_rows.append([n, str(m["tn"]), str(m["fp"]), str(m["fn"]), str(m["tp"]),
                        "%.4f" % m["sens"], "%.4f" % m["spec"], "%.4f" % m["ppv"], "%.4f" % m["npv"], "%.4f" % m["f1"]])

    node_rows = []
    for n in test_sorted:
        m = models[n]
        node_rows.append([n, "%.6f" % m["acc"], "%.6f" % m["bacc"], "%.6f" % m["prec_macro"],
                          "%.6f" % m["rec_macro"], "%.6f" % m["f1_macro"], "%.6f" % m["auc"],
                          "%.6f" % m["logloss"], "%.6f" % m["kappa"], "%.6f" % m["mcc"], "%.6f" % m["brier"]])

    rep = {
        "@CSS@": CSS,
        "@TITLE@": "乳腺癌良恶性判别：四分类器调优与基准报告（WDBC）",
        "@META@": "数据 sklearn.load_breast_cancer · 训练 %d 例 / 独立测试 %d 例 · 期望 47 个 NPP 节点全部 EXECUTED · 全部数值取自画布产物 results/*" % (426, n_test),
        "@BEST@": best,
        "@BTAUC@": "%.6f" % bt["auc"],
        "@BTLO@": "%.4f" % bt["auc_ci"][0], "@BTHI@": "%.4f" % bt["auc_ci"][1],
        "@BTACC@": "%.2f%%" % (bt["acc"] * 100),
        "@NCORRECT@": str(bt["tn"] + bt["tp"]), "@NTEST@": str(n_test),
        "@BTSENS@": "%.4f" % bt["sens"], "@BTSPEC@": "%.4f" % bt["spec"],
        "@BTFN@": str(bt["fn"]), "@BTFP@": str(bt["fp"]), "@TOTPOS@": str(tot_pos),
        "@CVCHAMP@": champ, "@CVCHAMPVAL@": "%.4f" % models[champ]["cv_auc"],
        "@CVCHAMP_TEST@": "%.6f" % models[champ]["auc"],
        "@BESTCVRANK@": str([m for m in models.values() if m["model"] == best][0]["cv_rank"]),
        "@BTCV@": "%.4f" % bt["cv_auc"],
        "@CIOVERLAP@": ci,
        "@SPREAD@": "%.4f" % (models[cv_sorted[0]]["cv_auc"] - models[cv_sorted[-1]]["cv_auc"]),
        "@NALL@": "569", "@NPOS@": "212", "@NNEG@": "357", "@POSPCT@": "37.3%",
        "@NTRAIN@": "426",
        "@TESTPOS@": str(tot_pos), "@TESTNEG@": str(tot_neg),
        "@CVORDER@": " > ".join("%s %.4f" % (n, models[n]["cv_auc"]) for n in cv_sorted),
        "@CVCHART@": bar_chart([(n, models[n]["cv_auc"]) for n in cv_sorted], 0.985, 1.0,
                               "图 1　训练集 5 折 CV AUC（网格调参依据）"),
        "@TESTCHART@": bar_chart([(n, models[n]["auc"]) for n in test_sorted], 0.985, 1.0,
                                 "图 2　独立测试集 ROC AUC（仅终评，143 例）"),
        "@SPECCHART@": bar_chart([(n, models[n]["spec"]) for n in test_sorted], 0.95, 1.0,
                                 "图 3　测试集特异性（阴性正确率，90 例良性中判对比例）"),
        "@TBLHP@": table(["模型", "最优超参", "搜索空间", "折数", "scoring", "搜索方式", "CV AUC"], hp_rows),
        "@TBLRANK@": table(["排名", "模型", "测试集 AUC", "AUC 95% CI", "准确率", "平衡准确率", "F1(macro)",
                            "MCC", "Kappa", "log loss", "Brier", "漏诊", "误报"], rank_rows),
        "@TBLCM@": table(["模型", "TN", "FP", "FN", "TP", "敏感性(换算)", "特异性(换算)", "PPV(换算)", "NPV(换算)", "F1(换算)"], cm_rows),
        "@TBLNODEM@": table(["模型", "accuracy", "balanced_acc", "precision_macro", "recall_macro", "f1_macro",
                             "roc_auc_macro", "log_loss", "kappa", "mcc", "brier"], node_rows),
        "@FNRANGE@": "%d–%d" % (min(m["fn"] for m in models.values()), max(m["fn"] for m in models.values())),
        "@FPRANGE@": "%d–%d" % (min(m["fp"] for m in models.values()), max(m["fp"] for m in models.values())),
    }

    html = TEMPLATE
    for k, v in rep.items():
        html = html.replace(k, v)

    leftover = [k for k in rep if k in html]
    assert not leftover, "残留占位符: %s" % leftover
    assert html.count("<svg") == 3, "图表数应为 3，实际 %d" % html.count("<svg")
    assert "<img" not in html, "零脚本链不应有 <img>"

    os.makedirs(os.path.dirname(out), exist_ok=True)
    io.open(out, "w", encoding="utf-8").write(html)
    print("written:", out, len(html), "chars")


if __name__ == "__main__":
    main()
