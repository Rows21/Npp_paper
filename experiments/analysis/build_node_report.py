"""Node-level primary-endpoint report for the refreshed NPP workflows."""
from pathlib import Path
from collections import Counter
import json,html,re,hashlib,sys,importlib.metadata
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from docx import Document
from docx.shared import Inches,Pt
from docx.oxml.ns import qn
from openpyxl.styles import Font,PatternFill

ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'analysis/node_study_20261029';FIG=OUT/'figures';FIG.mkdir(exist_ok=True)
def rd(name):return pd.read_csv(OUT/name)
def savefig(fig,name):
    fig.savefig(FIG/(name+'.png'),dpi=220,bbox_inches='tight');fig.savefig(FIG/(name+'.svg'),bbox_inches='tight');fig.savefig(FIG/(name+'.pdf'),bbox_inches='tight');plt.close(fig)
def main():
    runs=rd('run_inventory.csv');gt=rd('gt_comparison.csv');pairs=rd('pairwise_repeatability.csv');nodes=rd('node_inventory.csv');cl=rd('equivalence_classes.csv')
    secondary=[];datasets=[]
    names={'rf':'RandomForest','svm':'SVM','lr':'LogisticRegression','cb':'CatBoost'}
    for t in range(20,30):
        root=ROOT/'reports'/f'Task{t}';found=False
        for short,name in names.items():
            paths=list(root.rglob('eval_'+short+'.csv'))
            if paths:
                p=paths[0];d=pd.read_csv(p);r=d[d.iloc[:,0]=='accuracy']
                if len(r):secondary.append(dict(run=f'Auto_{t}',dataset='WDBC',model=name,accuracy=float(r.iloc[0,1]),source=str(p.relative_to(ROOT)),source_sha256=hashlib.sha256(p.read_bytes()).hexdigest()));found=True
        if not found:
            ps=list(root.rglob('comparison_metrics.csv'))
            if ps:
                p=ps[0];d=pd.read_csv(p);r=d[d.iloc[:,0]=='accuracy'].iloc[0]
                for name in names.values():
                    if name in d:secondary.append(dict(run=f'Auto_{t}',dataset='WDBC',model=name,accuracy=float(r[name]),source=str(p.relative_to(ROOT)),source_sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
        ps=list(root.rglob('wdbc.csv'))
        if ps:
            p=ps[0];d=pd.read_csv(p);datasets.append(dict(run=f'Auto_{t}',rows=len(d),columns=len(d.columns),source=str(p.relative_to(ROOT)),source_sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
    for p in sorted((ROOT/'Task2_NPPManual').rglob('Table_0001.csv'))[:1]:
        d=pd.read_csv(p).set_index('metric')
        for c,name in [('Logistic_Classifier','LogisticRegression'),('RF_Classifier','RandomForest'),('SVM_Classifier','SVM'),('CB_Classifier','CatBoost')]:secondary.append(dict(run='GT_2',dataset='Wisconsin Original',model=name,accuracy=float(d.loc['accuracy',c]),source=str(p.relative_to(ROOT)),source_sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
    pd.DataFrame(secondary).to_csv(OUT/'secondary_accuracy.csv',index=False,encoding='utf-8-sig');pd.DataFrame(datasets).to_csv(OUT/'dataset_inventory.csv',index=False,encoding='utf-8-sig')
    # Important training fields get a separate view from evaluation/plot presentation.
    training=[]
    for t in range(20,30):
        records=[json.loads(p.read_text(encoding='utf-8')) for p in (OUT/'evidence'/f'Auto_{t}').glob('*.json')]
        classifiers={r['type']:r['parameters'] for r in records if r['type'].startswith('MLClassification')}
        task=next(r for r in records if r['type']=='MLTask')
        training.append(dict(run=f'Auto_{t}',model_training_parameter_digest=hashlib.sha256(json.dumps(classifiers,sort_keys=True).encode()).hexdigest(),task_seed=task['parameters']['Seed'],task_train_ratio=task['parameters']['Ratio'],features=task['parameters'].get('config:FeatureColumns'),four_trainers_tuning=all(v['Tuning'] for v in classifiers.values()),four_trainers_cv5=all(v['Kfolds']==5 for v in classifiers.values()),four_trainers_roc_auc=all(v['Scoring']=='roc_auc' for v in classifiers.values())))
    td=pd.DataFrame(training);td['features']=td.features.apply(lambda x:json.dumps(x,ensure_ascii=False,sort_keys=True));td.to_csv(OUT/'training_invariants.csv',index=False,encoding='utf-8-sig')
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'svg.fonttype':'none','axes.spines.top':False,'axes.spines.right':False})
    fig,axs=plt.subplots(1,2,figsize=(12,4.2))
    for ax,fam in zip(axs,['Survival','Classification']):
        a=gt[gt.family==fam];x=np.arange(len(a));ax.plot(x,a.core_role_f1,'o-',color='#087f8c',label='Core-role F1');ax.plot(x,a.core_port_edge_f1,'s-',color='#b76b39',label='Direct port-edge F1');ax.plot(x,a.full_type_f1,'^-',color='#687c99',label='Full-canvas node-type F1');ax.set_xticks(x,[v.split('_')[-1] for v in a.run]);ax.set_ylim(0,1.06);ax.set_xlabel('Automatically generated task');ax.set_ylabel('Agreement with manual reference');ax.set_title(fam)
    handles,labels=axs[0].get_legend_handles_labels();fig.legend(handles,labels,loc='lower center',ncol=3,bbox_to_anchor=(.5,-.08));fig.tight_layout();savefig(fig,'01_reference_conformance')
    fig,axs=plt.subplots(1,3,figsize=(12.5,4.2));a=pairs[pairs.family=='Classification'];ids=[f'Auto_{t}' for t in range(20,30)]
    for ax,key,title in zip(axs,['full_graph_isomorphic','core_graph_isomorphic','core_parameter_graph_isomorphic'],['Full topology','17-role core topology','Core topology + settings']):
        m=np.eye(10)
        for r in a.itertuples():i,j=ids.index(r.run_a),ids.index(r.run_b);m[i,j]=m[j,i]=getattr(r,key)
        ax.imshow(m,vmin=0,vmax=1,cmap=matplotlib.colors.ListedColormap(['#edf0f4','#087f8c']));ax.set_xticks(range(10),range(20,30),rotation=90);ax.set_yticks(range(10),range(20,30));ax.set_title(title)
    fig.suptitle('New classification generations: exact equivalence after node-ID removal\nTeal = equal; pale = different. Diagonal excluded from the 45 pair comparisons.');fig.tight_layout(rect=(0,0,1,.86));savefig(fig,'02_generation_repeatability')
    # Functional diagram of the shared classification core. Four identical node-role branches.
    fig,ax=plt.subplots(figsize=(11,5));ax.set_xlim(-1.2,8.4);ax.set_ylim(-.7,5.4);ax.axis('off')
    def box(x,y,text,width=1.55,color='#eaf5f5'):
        ax.add_patch(FancyBboxPatch((x-width/2,y-.25),width,.5,boxstyle='round,pad=0.04',facecolor=color,edgecolor='#087f8c',lw=1.2));ax.text(x,y,text,ha='center',va='center',fontsize=9)
    def arrow(x,y,u,v):ax.annotate('',xy=(u,v),xytext=(x,y),arrowprops={'arrowstyle':'->','color':'#82939c','lw':1.1})
    box(3.5,4.8,'MLTask / split',2.2)
    for x,label in zip([0,2.3,4.6,6.9],['Random forest','SVM','Logistic regression','CatBoost']):
        box(x,3.5,label);box(x,2.1,'Prediction');box(x-.48,.6,'Evaluation',1.06);box(x+.68,.6,'Confusion',1.06)
        arrow(3.5,4.5,x,3.8);arrow(x,3.23,x,2.4);arrow(3.5,4.5,x+.48,2.4);arrow(x,1.8,x-.48,.9);arrow(x,1.8,x+.68,.9)
    ax.text(3.5,-.38,'1 split node + 4 training nodes + 4 predictions + 4 evaluations + 4 confusion matrices = 17 roles',ha='center',fontsize=10)
    fig.tight_layout();savefig(fig,'03_shared_classification_core')
    # Research design and conclusions, built as reviewable Word and HTML.
    doc=Document();sec=doc.sections[0];sec.left_margin=sec.right_margin=Inches(.7);sec.top_margin=sec.bottom_margin=Inches(.65)
    normal=doc.styles['Normal'];normal.font.name='Calibri';normal.font.size=Pt(10);normal._element.get_or_add_rPr().rFonts.set(qn('w:eastAsia'),'Microsoft YaHei');normal.paragraph_format.space_after=Pt(7)
    blocks=[]
    def h(t,l=1):doc.add_heading(t,l);blocks.append(f'<h{max(1,l)}>{html.escape(t)}</h{max(1,l)}>')
    def p(t):doc.add_paragraph(t);blocks.append('<p>'+html.escape(t)+'</p>')
    def table(d):
        tb=doc.add_table(rows=1,cols=len(d.columns));tb.style='Light Shading Accent 1'
        for c,v in zip(tb.rows[0].cells,d.columns):c.text=str(v)
        for _,r in d.iterrows():
            for c,v in zip(tb.add_row().cells,r):c.text='—' if pd.isna(v) else f'{v:.4g}' if isinstance(v,float) else str(v)
        for row in tb.rows:
            for cell in row.cells:
                for para in cell.paragraphs:
                    for run in para.runs:run.font.size=Pt(8)
        blocks.append('<div class="wide">'+d.to_html(index=False,border=0,float_format=lambda x:f'{x:.4g}',na_rep='—')+'</div>')
    def image(name,caption):doc.add_picture(str(FIG/(name+'.png')),width=Inches(6.7));blocks.append(f'<img src="figures/{name}.png">');p(caption)
    h('NPP 自动工作流的节点稳健性与可复现性评估',0)
    p('2026-10-29 更新｜主终点：人工 Ground truth 对齐与重复生成稳定性；次终点：分析结果。')
    p('本版替代上一版报告中的研究重点，并使用重构后的 reports/Task20–29；2026-10-26 的报告保留为历史快照。用户已确认 Task20–29 为全新生成的运行。两个任务的 prompt 尚待提供，因此本版先形成节点级证据、指标定义和逐项差异，prompt 合规性暂不打分。')
    h('1. 当前最有支持力的结论')
    p('分类任务的十次全新生成均重建了人工 GT 中相同的 17 个核心角色及其端口连接：核心角色 F1=1，核心直接端口边 F1=1，十个核心子图全部与 GT 同构，十次生成两两比较的 45 对核心拓扑均一致。该证据支持核心编排结构的生成稳定性。它不代表完整画布、方法参数或运行重放完全一致。')
    p('十次分类生成的四个训练节点设置完全相同，seed=42、5 折 CV、roc_auc 调参也一致；但与人工 GT 的数据、划分比例和搜索范围存在系统差异。含特征选择和评估指标选择的严格核心配置共 6 类，45 对中只有 10 对一致（22.2%）。不能将“相同节点”直接写为“相同分析过程”。')
    table(pd.DataFrame([
      ['分类 Task20–29','核心角色','17/17，10 次均完整','人工 GT 中的分析内核，不含预处理、报告和导出'],
      ['分类 Task20–29','核心端口连接','10/10 与 GT 完全一致','数值端口和方向均比较，节点 ID 不参与'],
      ['分类 Task20–29','核心生成稳定性','45/45 对拓扑相同','同 prompt/模型版本仍待日志与 prompt 核对'],
      ['分类 Task20–29','完整拓扑','4 类；21/45 对相同','额外导出/汇总路径存在变化'],
      ['分类 Task20–29','训练节点配置','40 个训练节点按类型均一致','只限四种训练节点，不含数据与评估配置'],
      ['分类 Task20–29','严格核心配置','6 类；10/45 对相同','包括特征列和评估指标选择'],
      ['生存 Task10–19','核心角色','5/5，10 次均完整','严格直接端口边与 GT 未完全相同'],
      ['执行重放','重复执行与抗扰动','尚未实验','静态结构与保存状态不能替代重放测试'],
    ],columns=['范围','指标','当前结果','边界']))
    image('01_reference_conformance','图 1. 完整画布、核心角色与核心端口分别呈现。完整画布得分较低不自动代表核心任务失败；核心高分也不能掩盖缺失的非核心功能。')
    h('2. 以人工 GT 为参照，先定义对齐层次')
    p('人工参照为 Task1_NPPManual/Task.npp（13 节点、18 条连接）与 Task2_NPPManual/Task_MLO.npp（31 节点、62 条连接）。它们在本版中作为人工参考实现，而不是未经审查的唯一正确解。prompt 到位后，需要确认哪些步骤为必需、哪些允许替代；不能将人工 GT 的所有界面或输出选择直接视为任务硬约束。')
    p('完整画布比较使用全部节点类型的多重集，保留重复出现的节点数。分类核心预先固定为 MLTask×1、四种分类器各×1、Prediction×4、Evaluation×4、ConfusionMatrix×4，共 17 个角色。生存核心固定为 KM 分析、KM 图、Cox 回归、PH 检验及 Schoenfeld 图，共 5 个角色。所有排除在核心之外的节点仍在全图清单与差异表中呈现，不将核心得分称为完整 GT 覆盖率。')
    p('Source/特征预处理、缺失填补、标准化、比较选模、可视化、表格/图像收集和报告交付应另外按任务角色核验，不能因实现节点名称不同就一律算错，也不能因核心相同而一律算通过。例如当前自动分类任务读取 WDBC，而人工分类 GT 使用 Wisconsin Original；CSVReader 与内置样本源也不属于同一种原始节点。')
    h('3. 主终点与操作定义')
    dictionary=pd.DataFrame([
      ['Node conformance','角色/节点多重集 Precision、Recall、F1','先按节点类型匹配；重复预测/评估节点再按上游分类器分支匹配'],
      ['Port-edge conformance','方向、起止角色、sourcePort、targetPort 的边 F1','F1=2TP/(自动边数+GT边数)；同一对节点的不同端口分别计数'],
      ['Dependency conformance','经中间节点可达的核心依赖对 F1','作为直接连线的补充；可达不证明中间脚本语义等价'],
      ['Critical parameter conformance','逐字段对照 seed、划分、CV、目标、特征、搜索范围','差异先列证据，再按 prompt 判断允许差异/违规；不把所有默认字段平均成总分'],
      ['Static structural soundness','DAG、无悬空节点 ID、核心角色齐全、分支隔离','当前观察性结构检查；不称为执行成功率或抗扰动通过率'],
      ['Generation repeatability','同条件独立生成的拓扑等价率、配置等价率、结构类别数','按完整画布/核心/核心配置分别报告；45 对相互依赖，实验单位仍为 10 次生成'],
      ['Execution repeatability','冻结图/参数/数据/环境后重复执行的一致性','待运行：数值容差、逐样本输出一致率、状态和错误日志'],
      ['Robustness under perturbation','列顺序、缺失值、无关字段、路径变更、故障注入后的行为','待运行：按预先定义的“结果保持、明确拒绝、局部修复”判断，而非都要求同一输出'],
      ['Secondary analytical outcomes','分类 Accuracy/AUC；生存系数/HR/CI/p 一致性','不作为节点结构正确性的替代；先核对同数据、同分割和同一产物批次'],
    ],columns=['维度','指标','实施规则'])
    dictionary.to_csv(OUT/'metric_dictionary.csv',index=False,encoding='utf-8-sig');table(dictionary)
    p('Precision=TP/自动生成项数，Recall=TP/GT 项数，F1 为二者调和均值。重复节点按实例计数，不用简单类型集合 Jaccard 替代数量匹配。图等价通过精确带节点类型与端口标签的同构核验，忽略 ID、名称、画布位置、颜色与布局；不是仅凭节点数量或哈希相同。搜索候选的逗号列表按集合标准化，嵌套列选择和类别搜索设置保留，缓存 transformedColumns 与显示性 ModelName 排除。')
    h('4. 分类工作流：稳定的内核与变化的外围')
    image('03_shared_classification_core','图 2. 与人工 GT 一致的 17 角色分类内核。图为功能说明，精确端口号和边清单见 CSV。')
    p('十个自动分类画布含 26–47 个节点、45–69 条端口连接，但内核始终为 17 个节点、20 个有向节点对和 36 条端口连接。GT 内核的三项数量也相同。同一节点对可由多条端口连接组成，边 F1 将这些端口连接分别计数。四种训练器各出现一次，每个预测分支只依赖一种训练器，训练器均在 MLTask 下游，四种模型均能到达评估节点。这些检查在 10/10 个保存图中满足。')
    image('02_generation_repeatability','图 3. 分类任务的两两等价矩阵。核心拓扑全部相同；包含特征选择和评估指标配置后，并非全部相同。对角线不计入 45 对。')
    table(cl[cl.family=='Classification'][['run','full_class','core_class','core_params_class']])
    p('Task23–29 的完整拓扑处于同一个等价类；Task20、21、22 分别形成另三类。用户确认它们为全新生成，本版据此视为生成样本；相同结构不据此推断为复制。prompt、系统提示、模型版本与工具可见范围待后续核对后，再明确哪些结构差异属于生成随机性。')
    p('严格核心配置的差异只出现在 MLTask 的特征选择与 MLEvaluation 的指标选择；四种训练节点的参数集合在十次生成间一致。Task20 使用未标准化的 30 个原始特征，其余任务选择 _z 特征。评估指标选择又形成若干配置类别；这些配置差异不应直接命名为模型算法不稳定。')
    h('5. 对齐人工 GT 时需要保留的偏差')
    table(pd.DataFrame([
      ['数据与特征','人工 GT：Wisconsin Original、9 特征','自动：WDBC、30 特征','可比较编排模式；完整分析等价与输出准确率暂不直接比较'],
      ['训练比例','人工 GT：0.80','自动十次：0.75','系统性设置差异；待 prompt 判定'],
      ['随机种子','人工 GT：42','自动十次：42','字段一致；未证明所有估计器内部随机状态受控'],
      ['CV 与评分','人工 GT：5 折、roc_auc','自动四模型：5 折、roc_auc','主要方法设置一致'],
      ['搜索范围','GT 包含其手工设定的范围','自动 RF/SVM/LR/CB 范围有多处不同','详细逐字段表已保留，不把更多候选误判为错误或优势'],
      ['标准化位置','人工 GT 中另有预处理分支','9/10 自动图 Normalizer 在 MLTask 划分之前','潜在数据泄漏结构；需确认拟合范围与执行实现'],
      ['全图功能覆盖','GT 包含收集器、ROC/混淆矩阵图及报告','自动更多采用文件导出与表格整形','待 prompt 将必需交付物与可替代实现映射'],
    ],columns=['项目','人工参照','自动生成','处理方式']))
    p('标准化先于 MLTask 的 9 个图中，不能仅因核心连接全部正确就认定分析方法正确。若 Normalizer 在整表上估计均值/方差，将在测试数据和 CV 验证折之间引入预处理信息共享；当前静态审计只标记风险，不估算偏倚，也不将其自动等同于错误输出。Task20 没有该上游节点，也不能因此获得整体“无泄漏”认证。')
    h('6. 生存任务：节点齐全不代表直接布线完全相同')
    p('Task10–19 全部包含人工 GT 的 5 个核心节点。直接端口边 F1 在 9 次运行中为 0.8571，Task17 为 0.6667；核心拓扑形成两类，45 对中 36 对相同（80%）。与 GT 的直接端口图均不完全同构。GT 将 Cox 输出数据表和模型分别送入 PH 检验；自动图通常直接将预处理数据送入 PH 检验，再接 Cox 模型，因此少了一条 GT 的直接数据路由。该路由差异可以是等价实现，须结合实际输入表核验。')
    p('Task17 的 Schoenfeld 绘图节点从 R Script 接收输入，而不是直接接 PH 检验节点，其核心依赖可达性也不同，应列为优先人工审查案例，不能仅凭节点存在或旧结果数值正确就宣布流程相同。该案例的输入来源、脚本转换和输出图需要在 prompt 约束下确认。')
    h('7. 复现证据和执行证据分别报告')
    p('当前分类图中，Task21、Task29 保存状态为 EXECUTED 且 17 个核心节点均为 EXECUTED；其余八个图为 IDLE，保存核心节点的 EXECUTED 数为 0。人工分类 GT 也为 IDLE，尽管目录中存在结果与模型。状态可以在运行后被参数修改或重置，因此既不能把它们判为失败，也不能据已存在的 CSV 或模型判为该归档的执行成功。归档与结果的批次绑定仍待核实。')
    p('因此，本版将“生成出的核心结构稳定”作为已经测得的结果，将“冻结工作流的重放一致性”和“扰动后的稳健性”列为待实验终点。现有静态检查只证明保存图满足若干结构条件，没有实际启动 NPP 节点执行。')
    execution=runs[runs.family=='Classification'][['run','workflow_state','nodes','core_nodes','core_executed_nodes']];table(execution)
    h('8. Accuracy 作为次要结果')
    p('本版重新提取了最新 Task20–29 的 Accuracy，记录文件路径与 SHA256，见 secondary_accuracy.csv。旧版 10 月 26 日的 Task20–29 指标属于旧工作流，不混入本版。人工分类 GT 与自动分类数据集不同，现有 Accuracy 仅用于各自描述，不用于主张自动流程优于 GT 或重放成功。生存任务的数值一致性可以作为任务输出保持的支持性证据，也不替代节点对齐。')
    ac=pd.DataFrame(secondary);tab=ac[ac.run!='GT_2'].pivot(index='run',columns='model',values='accuracy').reset_index();table(tab)
    h('9. 两个 prompt 到位后的工作与实验方案')
    p('收到 prompt 后，先建立“prompt 要求→人工 GT 功能角色→自动节点/路径→验收证据”的逐条映射，确定可接受的替代实现及关键参数容差。两组 prompt 中明确的数据、标准化、train/test 比例、候选模型、调参范围、选模规则与输出要求将优先于人工参考中偶然的实现选择。当前节点/边/配置比较可直接复用，prompt 合规字段保留待判定。')
    p('执行实验建议分成两部分：① 对已生成工作流冻结数据、图、参数、NPP/节点/运行时和依赖版本，每图在独立输出目录重放，记录节点级状态、错误、缓存策略及数值输出；② 预先定义输入扰动集合，分别测试无关列、列顺序、路径变化、缺失值增加及单节点失败。允许的响应包括保持语义输出、明确拒绝无效输入，以及只修复受影响分支。不能用节点数量、最终 Accuracy 或输出文件存在来代替这些终点。')
    p('统计单位为一次完整生成或一次独立执行，节点和 45 个两两比较不是新的独立样本。十次生成可报告 10/10、逐次指标和分布；在 prompt/环境一致性核实前，不报告生成成功率的统计置信区间，也不声称模型版本不变时的泛化保证。')
    h('10. 论文定位与可用文字')
    p('建议题目：Ground-truth conformance and generation repeatability of AI-orchestrated analytics workflows in NPP。研究问题依次为：自动生成是否重建人工 GT 的核心分析角色与依赖？哪些参数和外围功能发生变化？冻结后能否可靠重放并应对输入扰动？最终分析结果是否在可比条件下保持一致？这一顺序对应企业智能工作流的结构可靠性、可审计性与可复用性，与 EIS 官方范围中的智能工作流/自动化及企业分析方向相符。[1]')
    english=(
      'The primary outcomes were workflow conformance to manually assembled references and the repeatability of independently generated node structures. Analytical accuracy was treated as a secondary outcome. We compared complete canvases separately from an explicitly defined analytical core, retaining excluded preprocessing, reporting, and export functions in the full-graph audit. Node identifiers and canvas layout were ignored, while node types, model-branch roles, directed dependencies, numerical ports, and nested configuration settings were retained.\n\n'
      'Across ten newly generated classification workflows, all 17 core analytical roles and their port-labelled connections were recovered. Each core graph was isomorphic to the manual reference, and all 45 within-family pairs had equivalent core topology. The complete workflows formed four topology classes, whereas the core graphs including feature and evaluation settings formed six configuration classes. The four training-node configurations were identical across the ten generations, but the automated and manual workflows differed in dataset, training fraction, and search settings. These observations support repeatability of the core orchestration pattern rather than complete methodological equivalence.\n\n'
      'Static graph validity, saved execution state, and the presence of result files were evaluated as separate evidence. They did not establish successful replay or perturbation robustness. Confirmation of prompt-level conformance and prospective execution experiments is required before claiming end-to-end workflow reproducibility.'
    )
    for x in english.split('\n\n'):p(x)
    (OUT/'EIS_node_results_draft.txt').write_text(english,encoding='utf-8')
    p('[1] Enterprise Information Systems，官方 Aims and Scope：https://www.tandfonline.com/journals/teis20/about-this-journal （2026-10-29 核对）。本研究尚不代表已完成企业现场部署或业务收益验证。')
    h('11. 可核查产物')
    p('Excel 含逐次 GT 对比、全部节点与边、参数差异、两两等价、结构检查、预处理顺序审计及次要 Accuracy。evidence/ 为逐节点 JSON，记录原始设置、嵌套列选择、组件版本和端口缓存元数据；run_inventory.csv 固定每份源归档的 SHA256。图件提供 PNG/SVG/PDF。脚本为 analysis/node_study.py 与 analysis/build_node_report.py。')
    doc.save(OUT/'NPP_node_robustness_reproducibility.docx')
    css='body{max-width:1100px;margin:30px auto;padding:0 24px;font:16px/1.8 system-ui,"Microsoft YaHei",sans-serif;color:#243447}h1,h2{color:#087f8c}h1{font-size:29px}.wide{overflow:auto}table{border-collapse:collapse;width:100%;font-size:13px}td,th{padding:9px;border-bottom:1px solid #dce5eb;text-align:left;vertical-align:top}th{background:#eaf5f5}img{width:100%}nav{background:#eaf5f5;padding:14px}a{color:#087f8c}@media print{nav{display:none}body{font-size:10pt}}'
    (OUT/'NPP_node_robustness_reproducibility.html').write_text('<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>NPP 节点稳健性与可复现性</title><style>'+css+'</style><nav><a href="NPP_node_robustness_reproducibility.docx">Word 报告</a> · <a href="NPP_node_metrics.xlsx">Excel 指标</a></nav>'+''.join(blocks)+'</html>',encoding='utf-8')
    sheets={'Summary':'study_summary.csv','GT conformance':'gt_comparison.csv','Run inventory':'run_inventory.csv','Node role mapping':'node_role_matches.csv','Pairwise repeatability':'pairwise_repeatability.csv','Equivalence classes':'equivalence_classes.csv','Parameter conformance':'parameter_comparison.csv','Parameter variability':'parameter_invariants.csv','Training invariants':'training_invariants.csv','Static checks':'static_contract_checks.csv','Preprocessing order':'preprocessing_order_audit.csv','Secondary accuracy':'secondary_accuracy.csv','Datasets':'dataset_inventory.csv','Metric dictionary':'metric_dictionary.csv','All nodes':'node_inventory.csv','All edges':'edge_inventory.csv'}
    with pd.ExcelWriter(OUT/'NPP_node_metrics.xlsx',engine='openpyxl') as writer:
        pd.DataFrame([['主终点','人工 GT 对齐；生成稳定性；执行重放和扰动实验待补'],['范围','最新 20 个自动工作流 + 2 个人工 GT'],['用户确认','Task20–29 为全新生成；两个 prompt 待提供'],['核心边界','分类17角色；生存5角色；全图并行审计'],['次终点','Accuracy 按当前文件提取；GT 与自动分类数据不同'],['推断边界','静态正确性≠执行成功；相同拓扑≠参数/数据一致；两两45对不是45个独立实验'] ],columns=['项目','说明']).to_excel(writer,sheet_name='Read me',index=False)
        for sheet,name in sheets.items():rd(name).to_excel(writer,sheet_name=sheet,index=False)
        for ws in writer.book.worksheets:
            ws.freeze_panes='A2';ws.auto_filter.ref=ws.dimensions
            for c in ws[1]:c.font=Font(color='FFFFFF',bold=True);c.fill=PatternFill('solid',fgColor='087F8C')
            for col in ws.columns:ws.column_dimensions[col[0].column_letter].width=min(60,max(14,max(len(str(c.value or '')) for c in list(col)[:60])+2))
    protocol={'date':'2026-10-29','classification_generation_independence':'User confirmed newly generated workflows','prompt_survival':'pending','prompt_classification':'pending','model_and_system_prompt_versions':'pending','manual_references':['Task1_NPPManual/Task.npp','Task2_NPPManual/Task_MLO.npp'],'primary_endpoints':['ground-truth role and port-edge conformance','critical parameter conformance after prompt review','generation topology/configuration repeatability'],'pending_execution_endpoints':['fixed-workflow replay','perturbation robustness'],'secondary_endpoint':'analytical output agreement/accuracy under comparable data and split','source_and_environment_versions':{'networkx':importlib.metadata.version('networkx'),'pyarrow':importlib.metadata.version('pyarrow'),'python':'3.12'}}
    (OUT/'study_protocol_pending_prompts.json').write_text(json.dumps(protocol,ensure_ascii=False,indent=2),encoding='utf-8')
    print('Created node-focused DOCX/HTML, workbook, three vector figures, and prompt-pending protocol.')
if __name__=='__main__':sys.stdout.reconfigure(encoding='utf-8');main()
