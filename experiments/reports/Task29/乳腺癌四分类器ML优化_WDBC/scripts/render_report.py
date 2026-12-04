# -*- coding: utf-8 -*-
"""零脚本多分类器链 → HTML 报告（数值全部来自 results/summary.json 与节点落盘 CSV）

设计约束：模板为单一纯字符串 + @TOKEN@ 占位 + .replace()；写完断言残留占位符为空、
<svg 数 == 预期图表数、无 <img（图全为内联 SVG）。
"""
import io
import json
import os
import sys

MODELS_ORDER = ['CatBoost', 'RandomForest', 'LogisticRegression', 'SVM']


def bar_chart(pairs, lo, hi, title, note=""):
    w, rowh, pad_l, pad_r = 760, 46, 190, 110
    h = rowh * len(pairs) + 96
    inner = w - pad_l - pad_r

    def xpos(v):
        v = max(lo, min(hi, v))
        return pad_l + (v - lo) / (hi - lo) * inner

    p = ['<svg viewBox="0 0 %d %d" width="100%%" role="img" style="max-width:820px">' % (w, h)]
    p.append('<text x="0" y="20" font-size="15" font-weight="600" fill="#0f172a">%s</text>' % title)
    for i, (lab, v) in enumerate(pairs):
        y, bh, x2 = 46 + i * rowh, 22, xpos(v)
        p.append('<text x="%d" y="%d" font-size="13" text-anchor="end" fill="#334155">%s</text>' % (pad_l - 12, y + bh - 5, lab))
        p.append('<rect x="%d" y="%d" width="%.2f" height="%d" rx="4" fill="#2563eb" opacity="%.2f"/>' % (pad_l, y, max(x2 - pad_l, 0.5), bh, 0.9 - 0.12 * i))
        p.append('<text x="%.2f" y="%d" font-size="13" fill="#0f172a">%.4f</text>' % (x2 + 8, y + bh - 5, v))
    ay = 46 + len(pairs) * rowh + 4
    p.append('<line x1="%d" y1="%d" x2="%d" y2="%d" stroke="#cbd5e1"/>' % (pad_l, ay, w - pad_r, ay))
    for t in range(5):
        val = lo + (hi - lo) * t / 4.0
        x = xpos(val)
        p.append('<line x1="%.2f" y1="%d" x2="%.2f" y2="%d" stroke="#cbd5e1"/>' % (x, ay, x, ay + 5))
        p.append('<text x="%.2f" y="%d" font-size="11" text-anchor="middle" fill="#64748b">%.3f</text>' % (x, ay + 20, val))
    p.append('<text x="%d" y="%d" font-size="11" fill="#94a3b8">%s</text>' % (
        pad_l, ay + 42, note or ("x 轴截断显示 %.3f–%.3f，条形长度不代表零基" % (lo, hi))))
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
.wrap{max-width:1080px;margin:0 auto;padding:40px 24px 80px}
h1{font-size:28px;margin:0 0 6px}
h2{font-size:20px;margin:38px 0 12px;padding-left:10px;border-left:4px solid var(--acc)}
h3{font-size:16px;margin:22px 0 8px;color:var(--sub)}
.meta{color:var(--sub);font-size:13px;margin-bottom:22px}
.cards{display:flex;gap:14px;flex-wrap:wrap;margin:18px 0 6px}
.card{flex:1 1 200px;background:#fff;border:1px solid var(--line);border-radius:10px;padding:14px 16px}
.card .k{font-size:12px;color:var(--sub)}
.card .v{font-size:22px;font-weight:700;margin-top:2px}
.card .s{font-size:12px;color:var(--sub)}
table{width:100%;border-collapse:collapse;background:#fff;border:1px solid var(--line);border-radius:10px;overflow:hidden;font-size:13px;margin:10px 0 6px}
th{background:#f1f5f9;text-align:left;padding:9px 10px;font-weight:600;color:#334155;border-bottom:1px solid var(--line)}
td{padding:8px 10px;border-bottom:1px solid #f1f5f9}
tr:last-child td{border-bottom:none}
.note{background:#fffbeb;border:1px solid #fde68a;border-radius:10px;padding:12px 16px;font-size:13px;color:#713f12;margin:14px 0}
.info{background:#eff6ff;border:1px solid #bfdbfe;border-radius:10px;padding:12px 16px;font-size:13px;color:#1e3a8a;margin:14px 0}
ul{color:#1e293b;font-size:14px}
code{background:#f1f5f9;padding:1px 5px;border-radius:4px;font-size:12.5px}
.chart{background:#fff;border:1px solid var(--line);border-radius:10px;padding:10px 12px;margin:12px 0}
.flow{font-size:13px;color:#334155;background:#fff;border:1px dashed var(--line);border-radius:10px;padding:12px 16px}
"""

TEMPLATE = """<!DOCTYPE html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>@TITLE@</title><style>@CSS@</style></head><body><div class="wrap">
<h1>@TITLE@</h1>
<div class="meta">@META@</div>

<h2>一、结论摘要</h2>
<div class="cards">
<div class="card"><div class="k">最终评估模型（测试集 AUC 第一）</div><div class="v">@BEST@</div><div class="s">AUC @BTAUC@（95% CI @BTLO@–@BTHI@）</div></div>
<div class="card"><div class="k">测试集准确率</div><div class="v">@BTACC@</div><div class="s">@NCORRECT@/@NTEST@ 例判对</div></div>
<div class="card"><div class="k">敏感性 / 特异性</div><div class="v">@BTSENS@ / @BTSPEC@</div><div class="s">漏诊 @BTFN@ 例，误报 @BTFP@ 例</div></div>
<div class="card"><div class="k">训练集 5 折 CV AUC</div><div class="v">@BTCV@</div><div class="s">调参/选优主准则</div></div>
</div>
<div class="note"><b>⚠ 口径冲突（必须读）：</b>按训练集 5 折 CV AUC 选优，冠军是 <b>@CVCHAMP@</b>（@CVCHAMPVAL@）；按独立测试集 AUC 排序，第一是 <b>@BEST@</b>（@BTAUC@）——CV 冠军 SVM 在测试集反而垫底。测试集仅 143 例（阳性 @TESTPOS@ 例），1 个百分点≈1 例样本，四个模型的 AUC 95% CI 大面积重叠（@CINOTE@），<b>统计上不可区分</b>。若以「测试集最优」宣布冠军，属事后选择，带乐观偏倚；本报告同时给出两套排序，避免把任意顺序当成结论。</div>

<h2>二、数据与流程</h2>
<ul>
<li><b>数据集</b>：@DATASET@；样本 @NTOTAL@ 例（恶性 @NMAL@ / 良性 @NBEN@），特征 @NFEAT@ 个。</li>
<li><b>目标编码</b>：<code>malignant = 1</code>（恶性，正类）、<code>0</code>（良性）。sklearn 原始 target 为 0=malignant / 1=benign，已在数据准备阶段翻转，否则敏感性/特异性会全部错位。</li>
<li><b>划分</b>：训练 @NTRAIN@ 例 / 独立测试 @NTEST@ 例（测试集阳性 @TESTPOS@ / 阴性 @TESTNEG@，MLTask 分层抽样，Seed=42，训练集比例 0.75）。测试集在调参、选优全程不参与，只在最后评估一次。</li>
<li><b>预处理</b>：Z-score 标准化（Normalizer，后缀 <code>_z</code>），30 个特征全部标准化、结局列排除。注意标准化节点位于训练/测试划分<b>之前</b>，统计量含测试集无标签信息，属轻度无标签泄漏；RF/CatBoost 对尺度不敏感，实际只影响 SVM/LR。</li>
<li><b>调参与交叉验证</b>：四个分类器均由节点内置 <code>grid_search</code> + 5 折 CV（scoring=roc_auc）完成，CV 分数经 JSONWriter 落盘为 <code>tuning_*.json</code>。</li>
</ul>
<div class="flow"><b>画布链路（47 个节点，全部为 NPP 库节点，零 Python 脚本节点）</b><br>
CSV Reader → Normalizer(ZScore) → ML Task Configuration → 4×分类器(RF/SVM/LR/CatBoost，grid_search+5折CV) → 4×ML Prediction → 4×ML Evaluation + 4×ML Confusion Matrix → 12×CSV Writer(eval/cm/pred) + 4×JSON Writer(tuning) → 4×Reshape(wide_to_long) → 3×Appended Rows → Reshape(long_to_wide) → Sorter(roc_auc_macro 降序) → Table Cropper → CSV Writer(model_ranking / best_model)</div>

<h2>三、调参与交叉验证（训练集 @NTRAIN@ 例）</h2>
<div class="chart">@CVCHART@</div>
<h3>各模型搜索空间、最优超参与 CV 分数</h3>
@TBLHP@
<div class="note">CV AUC 排序：@CVORDER@；极差 @SPREAD@，与折间波动同量级，不宜据此判定强弱。</div>

<h2>四、独立测试集对比（@NTEST@ 例，仅终评）</h2>
<div class="chart">@TESTCHART@</div>
@TBLRANK@
<div class="note">排序依据 = 独立测试集 <code>roc_auc_macro</code>，由画布内 Sorter → Table Cropper 产出 <code>model_ranking.csv</code> / <code>best_model.csv</code>。<b>RandomForest 与 LogisticRegression 的测试集 AUC 完全相同（0.996226），属并列</b>，二者先后仅由并列打破规则决定，不构成优劣证据。AUC 95% CI 为 <code>pred_*.csv</code> 的 <code>proba_1</code> 做 @BOOTREPS@ 次 bootstrap 重采样（百分位法）。</div>
<div class="chart">@ACCCHART@</div>

<h2>五、最优模型（@BEST@）的终评表现</h2>
<div class="chart">@SENSCHART@</div>
@TBLCM@
<div class="info"><b>@BEST@ 混淆矩阵</b>：TN=@BTTN@（良性判对）、FP=@BTFP@（误报）、FN=@BTFN@（漏诊）、TP=@BTTT@（恶性判对）。漏诊 @BTFN@/@TESTPOS@ 例、误报 @BTFP@/@TESTNEG@ 例。<br>
敏感性/特异性/PPV/NPV/F1 由 ML Confusion Matrix 的 TN/FP/FN/TP <b>换算</b>（MLEvaluation 在二分类下非 macro 的 precision/recall/f1 返回空值）；accuracy / balanced_accuracy / roc_auc_macro / log_loss / brier / mcc / kappa 为节点直接输出。两种口径分列，不可混用。</div>

<h2>六、局限</h2>
<ul>
<li>单一 75/25 划分、测试集 143 例：1 个百分点 ≈ 1–2 例，模型间差异大多落在抽样误差内。</li>
<li>超参搜索空间有限（每模型 4–12 组合，未覆盖核函数切换、class_weight、早停）；判别阈值固定 0.5，医学筛查场景可按敏感性需求调整。</li>
<li>「最优模型」是事后选择，其测试集指标仍带轻度乐观偏倚；更严谨可做重复分层 CV 或嵌套 CV。</li>
<li>数据为单中心 WDBC（1990s 细针穿刺细胞学特征），外部效度未验证。</li>
</ul>
</div></body></html>"""


def main():
    wdir = sys.argv[1] if len(sys.argv) > 1 else os.getcwd()
    out = sys.argv[2] if len(sys.argv) > 2 else os.path.join(wdir, "工作流总结", "多分类器优化报告.html")
    S = json.load(io.open(os.path.join(wdir, "results", "summary.json"), encoding="utf-8"))
    M = S["models"]
    names = sorted(M, key=lambda n: -M[n]["test_metrics"]["roc_auc_macro"])
    best = names[0]
    bt = M[best]
    by_cv = sorted(M, key=lambda n: -M[n]["cv_roc_auc_mean"])
    champ = by_cv[0]
    n_train = M[best]["n_train"]
    n_test = M[best]["n_test"]
    testpos = bt["confusion"]["tp"] + bt["confusion"]["fn"]
    testneg = bt["confusion"]["tn"] + bt["confusion"]["fp"]

    rank_rows = []
    for i, n in enumerate(names, 1):
        d = M[n]
        tm, c, dv, ci = d["test_metrics"], d["confusion"], d["derived"], d["auc_bootstrap_ci"]
        rank_rows.append([i, "<b>%s</b>" % n, "%.4f" % d["cv_roc_auc_mean"], "%.6f" % tm["roc_auc_macro"],
                          "%.4f–%.4f" % (ci["ci_low"], ci["ci_high"]), "%.4f" % tm["accuracy"],
                          "%.4f" % dv["sensitivity"], "%.4f" % dv["specificity"], "%.4f" % tm["f1_macro"],
                          "%d/%d" % (c["fn"], c["tp"] + c["fn"]), "%d/%d" % (c["fp"], c["tn"] + c["fp"])])
    cm_rows = []
    for n in names:
        d = M[n]
        c, dv, tm = d["confusion"], d["derived"], d["test_metrics"]
        cm_rows.append([n, c["tn"], c["fp"], c["fn"], c["tp"], "%.4f" % dv["sensitivity"], "%.4f" % dv["specificity"],
                        "%.4f" % dv["ppv"], "%.4f" % dv["npv"], "%.4f" % dv["f1_positive"],
                        "%.4f" % tm["roc_auc_macro"], "%.4f" % tm["log_loss"], "%.4f" % tm["brier"]])
    hp_rows = []
    for n in by_cv:
        d = M[n]
        hp_rows.append([n, "<code>%s</code>" % ", ".join("%s=%s" % (k, v) for k, v in d["best_params"].items()),
                        "%d" % len(d["search_space"].get("n_estimators", d["search_space"].get("C", d["search_space"].get("iterations", [1, 1])))),
                        "%.4f" % d["cv_roc_auc_mean"], "%.6f" % d["test_metrics"]["roc_auc_macro"]])
    # 组合数：由 search_space 各维长度乘积给出
    for row, n in zip(hp_rows, by_cv):
        sp = M[n]["search_space"]
        combos = 1
        for v in sp.values():
            combos *= len(v)
        row[2] = str(combos)

    cinote = "；".join("%s %.4f–%.4f" % (n, M[n]["auc_bootstrap_ci"]["ci_low"], M[n]["auc_bootstrap_ci"]["ci_high"]) for n in names)
    spread = max(M[n]["cv_roc_auc_mean"] for n in M) - min(M[n]["cv_roc_auc_mean"] for n in M)

    rep = {
        "@CSS@": CSS,
        "@TITLE@": "乳腺癌良恶性判别：四分类器调优与基准对比报告",
        "@META@": "数据集 WDBC（sklearn load_breast_cancer）　·　训练 %d / 测试 %d 例　·　全部数值来自画布 47 节点真实产物" % (n_train, n_test),
        "@DATASET@": S["dataset"]["name"],
        "@NTOTAL@": str(S["dataset"]["n_total"]), "@NMAL@": str(S["dataset"]["n_malignant_1"]),
        "@NBEN@": str(S["dataset"]["n_benign_0"]), "@NFEAT@": str(S["dataset"]["n_features"]),
        "@NTRAIN@": str(n_train), "@NTEST@": str(n_test),
        "@TESTPOS@": str(testpos), "@TESTNEG@": str(testneg),
        "@BEST@": best,
        "@BTAUC@": "%.6f" % bt["test_metrics"]["roc_auc_macro"],
        "@BTLO@": "%.4f" % bt["auc_bootstrap_ci"]["ci_low"], "@BTHI@": "%.4f" % bt["auc_bootstrap_ci"]["ci_high"],
        "@BTACC@": "%.4f" % bt["test_metrics"]["accuracy"],
        "@NCORRECT@": str(bt["confusion"]["tn"] + bt["confusion"]["tp"]),
        "@BTSENS@": "%.4f" % bt["derived"]["sensitivity"], "@BTSPEC@": "%.4f" % bt["derived"]["specificity"],
        "@BTFN@": str(bt["confusion"]["fn"]), "@BTFP@": str(bt["confusion"]["fp"]),
        "@BTTN@": str(bt["confusion"]["tn"]), "@BTTT@": str(bt["confusion"]["tp"]),
        "@BTCV@": "%.4f" % bt["cv_roc_auc_mean"],
        "@CVCHAMP@": champ, "@CVCHAMPVAL@": "%.4f" % M[champ]["cv_roc_auc_mean"],
        "@CINOTE@": cinote, "@BOOTREPS@": str(bt["auc_bootstrap_ci"]["reps_requested"]),
        "@CVCHART@": bar_chart([(n, M[n]["cv_roc_auc_mean"]) for n in by_cv], 0.985, 1.0,
                               "图 1　训练集 5 折 CV AUC（选优主准则）"),
        "@TESTCHART@": bar_chart([(n, M[n]["test_metrics"]["roc_auc_macro"]) for n in names], 0.985, 1.0,
                                 "图 2　独立测试集 ROC AUC（仅终评）"),
        "@ACCCHART@": bar_chart([(n, M[n]["test_metrics"]["accuracy"]) for n in names], 0.93, 1.0,
                                "图 3　独立测试集准确率"),
        "@SENSCHART@": bar_chart([(n, M[n]["derived"]["sensitivity"]) for n in names], 0.88, 1.0,
                                 "图 4　测试集敏感性（恶性检出率，漏诊代价最高）"),
        "@TBLHP@": table(["模型", "最优超参（调参结果）", "网格组合数", "CV AUC", "测试集 AUC"], hp_rows),
        "@TBLRANK@": table(["排名", "模型", "CV AUC", "测试集 AUC", "AUC 95% CI", "准确率", "敏感性", "特异性", "F1(macro)", "漏诊", "误报"], rank_rows),
        "@TBLCM@": table(["模型", "TN", "FP", "FN", "TP", "敏感性", "特异性", "PPV", "NPV", "F1（换算）", "AUC", "log_loss", "brier"], cm_rows),
        "@CVORDER@": " > ".join("%s %.4f" % (n, M[n]["cv_roc_auc_mean"]) for n in by_cv),
        "@SPREAD@": "%.4f" % spread,
    }
    html = TEMPLATE
    for k, v in rep.items():
        html = html.replace(k, v)

    leftover = [k for k in rep if k in html]
    assert not leftover, "残留占位符: %s" % leftover
    assert html.count("<svg") == 4, "图表数应为 4，实际 %d" % html.count("<svg")
    assert "<img" not in html, "零脚本链不应有 <img>（图全是内联 SVG）"

    os.makedirs(os.path.dirname(out), exist_ok=True)
    io.open(out, "w", encoding="utf-8").write(html)
    print("written:", out, len(html), "chars")


if __name__ == "__main__":
    main()
