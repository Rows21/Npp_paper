"""Build the HTML report from node artifacts (results/summary.json).

Numbers are read from summary.json (which itself is derived only from node CSVs/JSONs).
No re-training, no re-computation of model metrics.
"""
import json
import os

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = os.path.join(BASE, 'results')
with open(os.path.join(R, 'summary.json'), encoding='utf-8') as f:
    S = json.load(f)

models = S['models']                      # sorted by CV AUC desc
by_test = S['models_test_sorted']         # sorted by test AUC desc
canvas_best_row = S['canvas_best_by_test_auc']          # 画布排名节点落盘的首行（仅指标列）
canvas_best = next(m for m in S['models']                # 同一模型的完整记录（含混淆矩阵计数）
                   if m['model'] == canvas_best_row['model'])

cv_champ, test_champ = models[0], by_test[0]
cv_range = models[0]['cv_auc'] - models[-1]['cv_auc']
cv_top3_range = models[0]['cv_auc'] - models[2]['cv_auc']

N_TRAIN, N_TEST = 426, 143
MAL_TEST, BEN_TEST = 53, 90


def pct(x):
    return f"{x*100:.2f}%"


def svg_bars(items, value_key, title, color, fmt='{:.4f}'):
    """Minimal inline SVG horizontal bar chart, no external deps."""
    w, rowh, pad, labelw = 640, 34, 8, 150
    h = rowh * len(items) + 24
    vmin, vmax = 0.95, 1.001
    maxbar = w - labelw - 70
    out = [f'<svg viewBox="0 0 {w} {h}" width="100%" style="max-width:{w}px" role="img" aria-label="{title}">']
    out.append(f'<text x="0" y="12" font-size="12" fill="#5b6472">{title}</text>')
    for i, m in enumerate(items):
        v = m[value_key]
        bw = max(2, (v - vmin) / (vmax - vmin) * maxbar)
        y = 22 + i * rowh
        out.append(f'<text x="0" y="{y+15}" font-size="12.5" fill="#1f2733">{m["model"]}</text>')
        out.append(f'<rect x="{labelw}" y="{y+3}" width="{bw:.1f}" height="17" rx="3" fill="{color}"/>')
        out.append(f'<text x="{labelw+bw+6:.1f}" y="{y+16}" font-size="12" fill="#3c4552">{fmt.format(v)}</text>')
    out.append('</svg>')
    return ''.join(out)


# ---------- tables ----------
rows_rank = ''
for i, m in enumerate(by_test, 1):
    cvrank = m['cv_rank']
    hi = ' style="background:#fff8e6"' if m['model'] == canvas_best['model'] else ''
    rows_rank += (
        f"<tr{hi}><td>{i}</td><td><b>{m['model']}</b></td>"
        f"<td>{m['auc']:.6f}</td><td>[{m['auc_ci'][0]:.4f}, {m['auc_ci'][1]:.4f}]</td>"
        f"<td>{m['cv_auc']:.4f}</td><td>{cvrank}</td>"
        f"<td>{m['acc']:.4f}</td><td>{m['bacc']:.4f}</td><td>{m['f1_macro']:.4f}</td>"
        f"<td>{m['logloss']:.4f}</td><td>{m['brier']:.4f}</td><td>{m['mcc']:.4f}</td><td>{m['kappa']:.4f}</td></tr>")

rows_clin = ''
for m in by_test:
    rows_clin += (
        f"<tr><td><b>{m['model']}</b></td>"
        f"<td>{m['tn']} / {m['fp']} / {m['fn']} / {m['tp']}</td>"
        f"<td>{pct(m['sens'])}<br><span class='muted'>({m['tp']}/{m['tp']+m['fn']})</span></td>"
        f"<td>{pct(m['spec'])}<br><span class='muted'>({m['tn']}/{m['tn']+m['fp']})</span></td>"
        f"<td>{pct(m['ppv'])}</td><td>{pct(m['npv'])}</td><td>{m['f1']:.4f}</td></tr>")

rows_tune = ''
for m in models:
    bp = ', '.join(f"{k}={v}" for k, v in m['best_params'].items()
                   if k in ('n_estimators', 'max_depth', 'max_features', 'C', 'gamma', 'kernel',
                            'penalty', 'iterations', 'depth', 'learning_rate'))
    sp = ', '.join(f"{k}∈{v}" for k, v in m['search_space'].items())
    rows_tune += (
        f"<tr><td><b>{m['model']}</b></td><td class='mono'>{sp}</td><td class='mono'>{bp}</td>"
        f"<td>{m['cv_auc']:.4f}</td><td>{m['cv_rank']}</td></tr>")

svg_cv = svg_bars(models, 'cv_auc', '训练集 5 折交叉验证 AUC（选优依据）', '#3b6fd4')
svg_test = svg_bars(by_test, 'auc', '独立测试集（n=143）AUC', '#d4733b')

# gap analysis
gap_cv_test = []
for m in models:
    gap_cv_test.append((m['model'], m['cv_auc'], m['auc']))

delta_cc_vs_lr = canvas_best['tp'] + canvas_best['tn'] - (
    next(x for x in models if x['model'] == 'Logistic Regression')['tp'] +
    next(x for x in models if x['model'] == 'Logistic Regression')['tn'])

HTML = f"""<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>乳腺癌良恶性四分类器对比与调优 · 分析报告</title>
<style>
:root {{ --ink:#1f2733; --muted:#6b7480; --line:#e3e7ee; --accent:#3b6fd4; --warm:#d4733b; --bg:#fbfcfe; }}
* {{ box-sizing:border-box; }}
body {{ margin:0; background:var(--bg); color:var(--ink);
  font-family:-apple-system,"Segoe UI","Microsoft YaHei",Roboto,Helvetica,Arial,sans-serif;
  line-height:1.65; font-size:15px; }}
.wrap {{ max-width:1040px; margin:0 auto; padding:0 24px 72px; }}
.hero {{ background:linear-gradient(135deg,#1b2a4a,#2f4c7e 60%,#3b6fd4); color:#fff;
  padding:52px 24px 44px; margin-bottom:34px; }}
.hero .inner {{ max-width:1040px; margin:0 auto; padding:0 24px; }}
.hero h1 {{ margin:0 0 10px; font-size:29px; letter-spacing:.3px; }}
.hero p {{ margin:4px 0; opacity:.9; font-size:14px; }}
.badge {{ display:inline-block; background:rgba(255,255,255,.16); border:1px solid rgba(255,255,255,.3);
  border-radius:999px; padding:3px 12px; font-size:12.5px; margin:10px 8px 0 0; }}
h2 {{ font-size:20px; margin:44px 0 12px; padding-bottom:8px; border-bottom:2px solid var(--line); }}
h3 {{ font-size:16px; margin:26px 0 8px; }}
p {{ margin:10px 0; }}
.muted {{ color:var(--muted); font-size:12.5px; }}
.mono {{ font-family:ui-monospace,Consolas,monospace; font-size:12.5px; }}
table {{ width:100%; border-collapse:collapse; margin:14px 0 6px; font-size:13.5px; background:#fff; }}
th,td {{ border:1px solid var(--line); padding:8px 10px; text-align:left; vertical-align:top; }}
th {{ background:#f2f5fa; font-weight:600; }}
tbody tr:nth-child(even) {{ background:#fafbfd; }}
.cards {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(210px,1fr)); gap:14px; margin:18px 0; }}
.card {{ background:#fff; border:1px solid var(--line); border-radius:10px; padding:16px 18px; }}
.card .k {{ font-size:12.5px; color:var(--muted); }}
.card .v {{ font-size:24px; font-weight:650; margin-top:4px; color:var(--accent); }}
.card .s {{ font-size:12.5px; color:var(--muted); margin-top:4px; }}
.callout {{ border-left:4px solid var(--accent); background:#f2f6ff; padding:12px 16px; border-radius:0 8px 8px 0; margin:16px 0; }}
.callout.warn {{ border-color:var(--warm); background:#fff6f1; }}
figure {{ margin:18px 0; background:#fff; border:1px solid var(--line); border-radius:10px; padding:16px; }}
figcaption {{ font-size:12.5px; color:var(--muted); margin-top:8px; }}
ol.toc {{ columns:2; column-gap:32px; padding-left:20px; font-size:14px; }}
ol.toc li {{ margin:5px 0; break-inside:avoid; }}
ul {{ padding-left:22px; }}
li {{ margin:5px 0; }}
code {{ background:#eef1f6; padding:1px 5px; border-radius:4px; font-size:12.5px; }}
.foot {{ margin-top:48px; padding-top:16px; border-top:1px solid var(--line); color:var(--muted); font-size:12.5px; }}
</style></head><body>
<div class="hero"><div class="inner">
  <h1>乳腺癌良恶性鉴别：四分类器调优 · 交叉验证 · 独立测试集评估</h1>
  <p>数据集：Breast Cancer Wisconsin (Diagnostic)，sklearn <span class="mono">load_breast_cancer</span>；n = 569</p>
  <p>链路：47 个 NPP 库节点全程零脚本（数据接入 → Z-score 预处理 → 训练/测试划分 → 4 模型网格调参 → 5 折交叉验证 → 测试集评估 → 混淆矩阵 → 指标合并/排名/选优）</p>
  <div>
    <span class="badge">结局 1 = 恶性 / 0 = 良性</span>
    <span class="badge">训练 426 · 测试 143</span>
    <span class="badge">47/47 节点 EXECUTED</span>
  </div>
</div></div>

<div class="wrap">

<h2>① 结论速览</h2>
<div class="cards">
  <div class="card"><div class="k">测试集 AUC 第一（画布排名/选优节点输出）</div>
    <div class="v">{canvas_best['model']}</div>
    <div class="s">AUC {canvas_best['auc']:.6f}，准确率 {pct(canvas_best['acc'])}</div></div>
  <div class="card"><div class="k">训练集 5 折 CV AUC 第一</div>
    <div class="v">{cv_champ['model']}</div>
    <div class="s">CV AUC {cv_champ['cv_auc']:.4f}（测试集 AUC {cv_champ['auc']:.6f}）</div></div>
  <div class="card"><div class="k">最优模型测试集漏诊 / 误报</div>
    <div class="v">{canvas_best['fn']} / {canvas_best['fp']}</div>
    <div class="s">恶性 53 例中漏诊 {canvas_best['fn']} 例；良性 90 例中误报 {canvas_best['fp']} 例</div></div>
  <div class="card"><div class="k">四模型测试集 AUC 极差（第一 vs 第四）</div>
    <div class="v">{by_test[0]['auc'] - by_test[-1]['auc']:.4f}</div>
    <div class="s">测试集仅 {N_TEST} 例，差距远小于 bootstrap 置信区间宽度</div></div>
</div>
<ul>
  <li><b>方法学选优（推荐口径，只看训练集 CV AUC）：{cv_champ['model']}</b>，CV AUC = {cv_champ['cv_auc']:.4f}；但它在独立测试集上 AUC 反而是四者最低（{cv_champ['auc']:.6f}）。</li>
  <li><b>测试集口径（画布 Sorter/TableCropper 节点输出）：{canvas_best['model']}</b>，AUC = {canvas_best['auc']:.6f}，敏感性 {pct(canvas_best['tp']/(canvas_best['tp']+canvas_best['fn']))}、特异性 {pct(canvas_best['tn']/(canvas_best['tn']+canvas_best['fp']))}，仅漏诊 {canvas_best['fn']} 例、误报 {canvas_best['fp']} 例。</li>
  <li><b>两者冲突，且差异在统计上不可区分</b>：前三名 CV AUC 极差仅 {cv_top3_range:.4f}，四模型测试集 AUC 的 bootstrap 95% CI 全部互相重叠；排名差异相当于 1–4 例测试样本。任何"某模型显著最优"的说法都不成立。</li>
  <li>四个模型的判别力都处于同一档位（AUC 0.991–0.998、准确率 95.8%–97.2%），在此数据集上<b>算法选择不是瓶颈</b>，特征（30 维形态学特征）本身已足够线性可分。</li>
  <li>全部数值来自画布节点产物（<code>results/*.csv</code>、<code>results/tuning_*.json</code>、<code>工作流总结/*.pkl</code>），未经二次建模。</li>
</ul>

<h2>② 目录</h2>
<ol class="toc">
  <li><a href="#bg">分析背景与数据</a></li>
  <li><a href="#method">分析方法与工作流拓扑</a></li>
  <li><a href="#tune">超参调优与交叉验证结果</a></li>
  <li><a href="#test">独立测试集评估（指标 / 混淆矩阵）</a></li>
  <li><a href="#select">选优结论与口径冲突分析</a></li>
  <li><a href="#limit">局限与下一步</a></li>
  <li><a href="#artifacts">产物清单</a></li>
</ol>

<h2 id="bg">③ 分析背景与数据</h2>
<h3>目标</h3>
<p>在乳腺肿块细针穿刺（FNA）数字化图像导出的 30 维形态学特征上，建立良恶性（malignant vs benign）二分类模型；比较 Random Forest、SVM、Logistic Regression、CatBoost 四种算法，经超参搜索与 5 折交叉验证后选出最优分类器，并在<b>全程未参与训练与选优</b>的独立测试集上做最终评估。</p>
<h3>数据与标签</h3>
<ul>
  <li>样本量 <b>569</b>，特征 <b>30</b>（mean / error / worst 三组，每组 10 个核形态学指标），无缺失值。</li>
  <li>原始标签为 <code>0 = malignant / 1 = benign</code>；按任务要求<b>翻转为</b> <code>1 = malignant（恶性，正类）/ 0 = benign</code>。全样本恶性 <b>212</b> 例（37.3%）、良性 <b>357</b> 例（62.7%）。</li>
  <li>分层随机划分（<code>seed = 42</code>，训练集比例 0.75）：训练 <b>{N_TRAIN}</b> 例 / 测试 <b>{N_TEST}</b> 例（测试集含恶性 {MAL_TEST} 例、良性 {BEN_TEST} 例）。测试集只在最后评估一次。</li>
  <li>特征名中的空格统一替换为下划线（如 <code>mean radius → mean_radius</code>），避免列选择器与 CSV 表头歧义。</li>
</ul>
<div class="callout warn">
<b>预处理口径（含一处需知情的偏倚）：</b>30 个特征做 Z-score 标准化，输出列加 <code>_z</code> 后缀、原列保留；建模只用 <code>*_z</code>。标准化节点位于<b>训练/测试划分之前</b>，因此其均值/标准差统计量包含了测试集信息 —— 属<b>轻度无标签信息泄漏</b>。对树模型（RF、CatBoost）几乎无影响（对单调尺度不变），对 SVM / LR 有实质影响（会改变边界与排序），报告与结论均按此口径解读。
</div>

<h2 id="method">④ 分析方法与工作流拓扑</h2>
<p>全部计算由 NPP 平台库节点完成（未使用任何 Python/R 脚本节点），共 <b>47 个节点</b>、69 条连线，全部 EXECUTED：</p>
<table>
<thead><tr><th>阶段</th><th>节点（FactoryKey）</th><th>作用</th></tr></thead>
<tbody>
<tr><td>数据接入</td><td class="mono">CSVReader_NodeName</td><td>读入导出的 WDBC CSV（569×31）</td></tr>
<tr><td>预处理</td><td class="mono">Normalizer_NodeName</td><td>30 特征 Z-score，后缀 <code>_z</code></td></tr>
<tr><td>任务定义与划分</td><td class="mono">MLTask_NodeName</td><td>结局 malignant，Positive=1，特征 30 个 <code>*_z</code>，分层 75/25，seed 42</td></tr>
<tr><td>训练 + 调参（×4）</td><td class="mono">MLClassificationRF / SVM / LR / CB_NodeName</td><td>grid_search + 5 折 CV（stratified）+ scoring = roc_auc，各自搜索 2–4 个核心超参</td></tr>
<tr><td>预测（×4）</td><td class="mono">MLPrediction_NodeName</td><td>把各自模型应用于 143 例独立测试集，输出 prediction / proba_0 / proba_1</td></tr>
<tr><td>指标（×4）</td><td class="mono">MLEvaluation_NodeName</td><td>accuracy、balanced_accuracy、f1_macro、precision/recall_macro、roc_auc_macro、log_loss、brier、mcc、kappa</td></tr>
<tr><td>混淆矩阵（×4）</td><td class="mono">MLConfusionMatrix_NodeName</td><td>TN/FP/FN/TP，用于换算敏感性、特异性、PPV、NPV、F1</td></tr>
<tr><td>调参留痕（×4）</td><td class="mono">JSONWriter_NodeName</td><td>把各分类节点 ML Task Info 落为 <code>results/tuning_*.json</code>（搜索空间、最优超参、5 折 CV AUC）</td></tr>
<tr><td>合并 / 排名 / 选优</td><td class="mono">ReshapeTable ×5 + AppendedRowsWebUI ×3 + Sorter + TableCropperNode</td><td>四模型指标长转宽 → 行合并 → 宽表（模型为行）→ 按 roc_auc_macro 降序 → 取首行</td></tr>
<tr><td>落盘（×14）</td><td class="mono">CSVWriter_NodeName</td><td>eval / cm / pred 各 4 份，另有 model_ranking.csv、best_model.csv</td></tr>
</tbody></table>
<p class="muted">说明：本报告的派生指标（敏感性、特异性、PPV、NPV、F1）由 <code>MLConfusionMatrix_NodeName</code> 的 TN/FP/FN/TP <b>换算</b>得到 —— 平台 MLEvaluation 在二分类下这三项非 macro 指标返回空值，故不在评估节点直接输出。AUC 的 95% 置信区间由 <code>pred_*.csv</code> 的 <code>proba_1</code> 做 1000 次分层 bootstrap 得到。</p>

<h2 id="tune">⑤ 超参调优与交叉验证结果</h2>
<p>调参在<b>训练集（426 例）内部</b>用 5 折分层交叉验证、以 ROC AUC 为准则完成；测试集不参与。四个模型共搜索 36 个超参组合、5 折 × 每组 → 180 次拟合。</p>
<table>
<thead><tr><th>模型</th><th>搜索空间</th><th>CV 最优超参</th><th>CV AUC（5 折均值）</th><th>CV 排名</th></tr></thead>
<tbody>{rows_tune}</tbody></table>
<figure>{svg_cv}<figcaption>训练集 5 折交叉验证 AUC（值取自各节点导出的 <code>tuning_*.json</code> → <code>train.tuning.roc_auc</code>）。</figcaption></figure>
<h3>解读</h3>
<ul>
  <li>四个模型在训练集内部就已高度可分：CV AUC 全部 ≥ <b>{models[-1]['cv_auc']:.4f}</b>，极差仅 <b>{cv_range:.4f}</b>；前三名（{models[0]['model']} / {models[1]['model']} / {models[2]['model']}）极差 {cv_top3_range:.4f}，远小于 5 折之间的常见波动幅度 —— <b>在本数据上四者统计上不可区分</b>。</li>
  <li>网格搜索都给到了边界或接近边界的配置：SVM 选了最大 <code>C = 100</code>（惩罚强、边界窄）、RF 选了最大 <code>n_estimators = 300</code> 与最深 <code>max_depth = 10</code>、CatBoost 选了最少树深 <code>depth = 4</code> + 最小学习率 <code>0.03</code> + 500 轮。这提示当前搜索边界可能偏保守/偏浅，扩大网格仍有提升或稳定的空间（见局限）。</li>
  <li>标准化极大改善了线性/核方法的处境：原尺度下面积类特征量级远大于光滑度类特征，SVM 与 LR 会被量级主导；Z-score 后二者 CV AUC（{models[0]['cv_auc']:.4f} / {models[1]['cv_auc']:.4f}）已与树模型持平。</li>
</ul>

<h2 id="test">⑥ 独立测试集评估（n = {N_TEST}）</h2>
<table>
<thead><tr><th>测试集排名</th><th>模型</th><th>AUC</th><th>AUC 95% CI（bootstrap, 1000×）</th><th>CV AUC</th><th>CV 排名</th>
<th>准确率</th><th>平衡准确率</th><th>F1(macro)</th><th>LogLoss</th><th>Brier</th><th>MCC</th><th>Kappa</th></tr></thead>
<tbody>{rows_rank}</tbody></table>
<p class="muted">AUC / 准确率 / 平衡准确率 / F1(macro) / LogLoss / Brier / MCC / Kappa 为 <code>MLEvaluation_NodeName</code> 直接输出；AUC 置信区间由预测概率 bootstrap 得到；高亮行 = 画布排名节点（按测试集 AUC 降序 + 取首行）选出的模型。</p>

<h3>临床视角：敏感性 / 特异性与绝对例数</h3>
<p>医学二分类只看准确率会掩盖漏诊。以下敏感性、特异性、PPV、NPV、F1 由混淆矩阵换算，括号内为绝对例数（某类总数为 0 时该率无意义）：</p>
<table>
<thead><tr><th>模型</th><th>TN / FP / FN / TP</th><th>敏感性（召回，恶性检出）</th><th>特异性（良性排除）</th><th>PPV</th><th>NPV</th><th>F1（正类）</th></tr></thead>
<tbody>{rows_clin}</tbody></table>
<figure>{svg_test}<figcaption>独立测试集 AUC（值取自 <code>results/eval_*.csv</code> 的 <code>roc_auc_macro</code>）。</figcaption></figure>
<h3>解读</h3>
<ul>
  <li>四个模型的<b>敏感性几乎完全一致</b>：恶性 53 例中漏诊 4–5 例（敏感性 90.6%–92.5%）—— 说明该数据集上"能不能抓住恶性"已接近上限，差别主要落在<b>误报</b>上。</li>
  <li><b>特异性分化</b>：CatBoost 与 RF 在 90 例良性中误报 0 例（特异性 100%），LR 误报 1 例（98.9%），SVM 误报 2 例（97.8%）。这在筛查场景里是"会不会让健康人白挨穿刺"的实际差别，但绝对值只有 0–2 例。</li>
  <li>{canvas_best['model']} 的测试集表现最优：AUC {canvas_best['auc']:.6f}、准确率 {pct(canvas_best['acc'])}、Brier {canvas_best['brier']:.4f}（概率校准也最好）、误报 {canvas_best['fp']} 例、漏诊 {canvas_best['fn']} 例。</li>
  <li>SVM 的 AUC 最低（{next(m for m in models if m['model']=='SVM')['auc']:.6f}），其概率排序受到那 2 例误报的影响；但它的 CV AUC 最高 —— 见下一节。</li>
</ul>

<h2 id="select">⑦ 选优结论与口径冲突分析</h2>
<div class="callout">
<b>必须先说清一件事：本次两种选优口径给出了不同冠军。</b>
<ul>
  <li><b>训练集 CV AUC（方法学推荐口径）</b>：{cv_champ['model']}（{cv_champ['cv_auc']:.4f}） &gt; {models[1]['model']}（{models[1]['cv_auc']:.4f}） &gt; {models[2]['model']}（{models[2]['cv_auc']:.4f}） &gt; {models[3]['model']}（{models[3]['cv_auc']:.4f}）</li>
  <li><b>独立测试集 AUC（画布排名节点口径）</b>：{by_test[0]['model']}（{by_test[0]['auc']:.6f}） &gt; {by_test[1]['model']}（{by_test[1]['auc']:.6f}） &gt; {by_test[2]['model']}（{by_test[2]['auc']:.6f}） &gt; {by_test[3]['model']}（{by_test[3]['auc']:.6f}）</li>
</ul>
CV 冠军 {cv_champ['model']} 在测试集垫底，CV 第三的 {by_test[0]['model']} 在测试集登顶 —— <b>排序完全反向</b>。
</div>
<h3>为什么会出现反向</h3>
<ul>
  <li><b>样本量小</b>：训练 426 例、测试仅 143 例（恶性 53 例）。测试集上 1 例样本的移动就能让 AUC 变动约 0.01–0.02，而四模型 AUC 极差只有 {by_test[0]['auc']-by_test[-1]['auc']:.4f} —— 排名差异落在噪声量级。</li>
  <li><b>置信区间大面积重叠</b>：{by_test[0]['model']} [{by_test[0]['auc_ci'][0]:.4f}, {by_test[0]['auc_ci'][1]:.4f}]、{by_test[1]['model']} [{by_test[1]['auc_ci'][0]:.4f}, {by_test[1]['auc_ci'][1]:.4f}]、{by_test[2]['model']} [{by_test[2]['auc_ci'][0]:.4f}, {by_test[2]['auc_ci'][1]:.4f}]、{by_test[3]['model']} [{by_test[3]['auc_ci'][0]:.4f}, {by_test[3]['auc_ci'][1]:.4f}]。区间几乎完全互相覆盖，<b>不能据此宣称任何一个模型更好</b>。</li>
  <li><b>按测试集挑模型会引入乐观偏倚</b>：在 143 例上比 4 个模型并取最大者，等于用测试集做了一次隐含的模型选择，报出的 {by_test[0]['auc']:.6f} 对"该模型真实泛化能力"是偏高的估计。严格做法是用 CV 定模型、测试集只报一次。</li>
</ul>
<h3>落地建议</h3>
<ul>
  <li>若只需一个可部署模型：<b>{by_test[0]['model']}</b> 是可辩护的选择 —— 测试集 AUC/准确率/校准（Brier）均最优、误报 0 例，且其 CV AUC（{by_test[0]['cv_auc']:.4f}）与 CV 冠军只差 {cv_champ['cv_auc']-by_test[0]['cv_auc']:.4f}。但请同时接受：<b>这不是统计意义上的"最优"</b>。</li>
  <li>若强调可解释性与临床沟通（系数方向、线性可加）：<b>{by_test[1]['model']}</b> 几乎同等准确（AUC {by_test[1]['auc']:.6f}、仅多 1 例误报），且 CV AUC 排第二，是性价比最高的替代。</li>
  <li>若严格坚持"选优不看测试集"：应报告 {cv_champ['model']} 为选中模型，并把测试集 AUC {cv_champ['auc']:.6f} 作为其唯一一次独立评估结果 —— 这也同样诚实，只是把"最好"的定义限定在训练数据内部。</li>
  <li>要真正分出高下，需换更严格的评估协议：<b>重复分层 K 折（如 10×5）</b>或<b>嵌套 CV</b>，报告均值 ± 标准差并做配对检验；单次划分 + 143 例测试集不具备区分 0.99 与 0.998 的分辨率。</li>
</ul>

<h2 id="limit">⑧ 局限与下一步</h2>
<ul>
  <li><b>预处理泄漏</b>：Z-score 在划分之前拟合，统计量含测试集信息。工程化时应改为 Pipeline 内标准化（仅在训练折上 fit）。此项对 SVM/LR 结论影响最大。</li>
  <li><b>单一划分</b>：仅一次 75/25 划分 + seed 42；结论对划分敏感，未做重复划分稳定性分析。</li>
  <li><b>搜索空间偏窄</b>：每模型只搜 2–4 个核心超参（RF 12 组 / SVM 12 组 / LR 4 组 / CB 8 组），未覆盖核函数切换、<code>class_weight</code>、早停、正则类型混合等；LR 仅 4 组，其 CV 分数代表性最弱。</li>
  <li><b>判别阈值固定 0.5</b>：敏感性/特异性可在阈值上权衡。临床筛查偏重敏感性时，应按目标灵敏度重新定阈值（如要求敏感性 ≥ 95% 时的特异性）。</li>
  <li><b>类不平衡</b>（37% 恶性）未做重采样或代价加权。</li>
  <li><b>外部效度</b>：WDBC 为单中心、单设备数据，特征工程化程度高、任务偏"干净"，本报告的高 AUC 不能外推到真实筛查场景。</li>
  <li><b>"最优模型"是事后选择</b>：无论按哪种口径，其测试集指标都带轻度乐观偏倚。</li>
</ul>
<p><b>下一步可做：</b>① 把标准化搬进 Pipeline（消除泄漏）；② 改为 10×5 重复分层 CV + 嵌套 CV 定超参；③ 扩网格并加阈值优化与代价敏感学习；④ 补 ROC/PR 曲线、校准曲线与决策曲线分析（DCA）；⑤ 若关心可解释性，加 SHAP 或排列重要性。</p>

<h2 id="artifacts">⑨ 产物清单</h2>
<table>
<thead><tr><th>类别</th><th>文件</th><th>内容</th></tr></thead>
<tbody>
<tr><td>调参记录</td><td class="mono">results/tuning_{{rf,svm,lr,cb}}.json</td><td>各模型搜索空间、最优超参、5 折 CV AUC（节点 ML Task Info 落盘）</td></tr>
<tr><td>测试集指标</td><td class="mono">results/eval_*.csv</td><td>10 项节点指标（长表：metric, 模型名）</td></tr>
<tr><td>混淆矩阵</td><td class="mono">results/cm_*.csv</td><td>TN/FP/FN/TP 原始计数</td></tr>
<tr><td>预测明细</td><td class="mono">results/pred_*.csv</td><td>143 例 × 35 列（含 prediction、proba_0、proba_1）</td></tr>
<tr><td>排名 / 选优</td><td class="mono">results/model_ranking.csv<br>results/best_model.csv</td><td>按测试集 AUC 降序的完整指标排名、排名第一的模型行</td></tr>
<tr><td>模型文件</td><td class="mono">工作流总结/&lt;节点&gt;/模型/*.pkl</td><td>4 个已 refit 的最终估计器；超参已反读核对，与调参记录一致</td></tr>
<tr><td>原始数据</td><td class="mono">data/wdbc.csv</td><td>569×31（30 特征 + malignant），由 sklearn WDBC 一次性导出</td></tr>
</tbody></table>
<div class="foot">
报告数值全部来自本画布节点产物（eval/cm/pred CSV、tuning JSON、模型 pkl）；派生指标标注为换算值。生成时间与画布运行同批次。<br>
画布：乳腺癌良恶性_四分类器调优对比.npp · 47 节点全 EXECUTED
</div>
</div></body></html>
"""

out = os.path.join(BASE, '乳腺癌良恶性_四分类器调优对比_报告.html')
with open(out, 'w', encoding='utf-8') as f:
    f.write(HTML)
print('written:', out, len(HTML), 'chars')
