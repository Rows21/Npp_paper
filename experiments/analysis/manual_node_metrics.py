"""Evaluate ALL Manual node instances, then summarize run-level Accuracy/F1/MCC.

Conventional Accuracy and MCC require negatives. Their explicitly bounded,
family-specific candidate universe is frozen from the Manual plus all ten
observed generated workflows; it is NOT the full NPP node catalogue.
"""
from pathlib import Path
from collections import Counter,defaultdict
import io,json,hashlib,tarfile,re,math,sys
import xml.etree.ElementTree as ET
import lz4.frame
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score,f1_score,matthews_corrcoef,confusion_matrix
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from docx import Document
from docx.shared import Inches,Pt
from docx.oxml.ns import qn
from openpyxl.styles import Font,PatternFill
import html

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'analysis/manual_node_metrics_20261029';OUT.mkdir(exist_ok=True)
NS={'c':'http://www.decisionlinnc.org/2008/09/XMLConfig'}
def ent(e):return {x.get('key'):x.get('value') for x in e.findall('c:entry',NS)}
def read_nodes(p,rid,family):
    z=tarfile.open(fileobj=io.BytesIO(lz4.frame.decompress(p.read_bytes())))
    r=ET.fromstring(z.extractfile('workflow.decisionlinnc').read());nodes=[]
    for nd in r.find("c:config[@key='nodes']",NS):
        e=ent(nd);s=ET.fromstring(z.extractfile(e['node_settings_file']).read());ne=ent(s)
        factory=ne['factory'].split(',')[0].strip()
        nodes.append(dict(run=rid,family=family,node_id=int(e['id']),factory=factory,type=factory.split('.')[-1].removesuffix('NodeFactory'),display_resource=ne.get('node-name'),state=ne.get('state'),version=ne.get('node-bundle-version')))
    return nodes,dict(run=rid,family=family,path=str(p.relative_to(ROOT)),sha256=hashlib.sha256(p.read_bytes()).hexdigest(),nodes=len(nodes))
def save(rows,name):pd.DataFrame(rows).to_csv(OUT/name,index=False,encoding='utf-8-sig')
def main():
    inventory=[];sources=[]
    for i in [1,2]:
        p=next((ROOT/f'Task{i}_NPPManual').rglob('*.npp'));a,b=read_nodes(p,f'GT_{i}','Survival' if i==1 else 'Classification');inventory+=a;sources.append(b)
    for t in range(10,30):
        ps=list((ROOT/'reports'/f'Task{t}').rglob('*.npp'));assert len(ps)==1
        a,b=read_nodes(ps[0],f'Auto_{t}','Survival' if t<20 else 'Classification');inventory+=a;sources.append(b)
    inv=pd.DataFrame(inventory);save(inventory,'node_inventory.csv');save(sources,'source_manifest.csv')
    metrics=[];slots=[];manual_map=[];extra=[];universe_rows=[];sensitivity=[]
    for family,gid in [('Survival','GT_1'),('Classification','GT_2')]:
        family_inv=inv[inv.family==family];manual=family_inv[family_inv.run==gid]
        groups={rid:Counter(df.factory) for rid,df in family_inv.groupby('run')}
        caps=Counter()
        for c in groups.values():caps|=c
        universe=[(f,i) for f in sorted(caps) for i in range(1,caps[f]+1)]
        truth=np.array([int(i<=groups[gid][f]) for f,i in universe])
        assert truth.sum()==len(manual)
        for f in sorted(caps):
            universe_rows.append(dict(family=family,factory=f,type=f.split('.')[-1].removesuffix('NodeFactory'),manual_required_count=groups[gid][f],candidate_capacity=caps[f],candidate_negative_slots=caps[f]-groups[gid][f]))
        for rid,c in sorted(groups.items(),key=lambda x:(not x[0].startswith('GT'),int(x[0].split('_')[1]))):
            if rid==gid:continue
            pred=np.array([int(i<=c[f]) for f,i in universe]);tn,fp,fn,tp=confusion_matrix(truth,pred,labels=[0,1]).ravel()
            acc=accuracy_score(truth,pred);f1=f1_score(truth,pred);mcc=matthews_corrcoef(truth,pred)
            row=dict(run=rid,family=family,manual_reference=gid,manual_nodes=len(manual),generated_nodes=sum(c.values()),candidate_slots=len(universe),TP=int(tp),FP=int(fp),FN=int(fn),TN=int(tn),Accuracy=acc,F1=f1,MCC=mcc,Precision=tp/(tp+fp),Recall=tp/(tp+fn),complete_manual_node_coverage=fn==0)
            assert tp==sum((groups[gid]&c).values()) and tp+fn==len(manual)
            assert math.isclose(f1,2*tp/(len(manual)+sum(c.values())))
            assert math.isclose(acc,(tp+tn)/len(universe))
            assert math.isclose(mcc,(tp*tn-fp*fn)/math.sqrt((tp+fp)*(tp+fn)*(tn+fp)*(tn+fn)))
            metrics.append(row)
            for (f,i),y,yp in zip(universe,truth,pred):
                slots.append(dict(run=rid,family=family,factory=f,type=f.split('.')[-1].removesuffix('NodeFactory'),instance_slot=i,manual_required=int(y),generated=int(yp),classification='TP' if y and yp else 'FN' if y else 'FP' if yp else 'TN'))
            generated=family_inv[family_inv.run==rid]
            for f,df in manual.groupby('factory'):
                gtids=sorted(df.node_id.tolist());aids=sorted(generated.loc[generated.factory==f,'node_id'].tolist())
                for i,nid in enumerate(gtids):manual_map.append(dict(run=rid,family=family,manual_node_id=nid,type=df.iloc[0].type,factory=f,instance_slot=i+1,status='present' if i<len(aids) else 'missing',automatic_node_id=aids[i] if i<len(aids) else None))
            for f,df in generated.groupby('factory'):
                ids=sorted(df.node_id.tolist())
                for i,nid in enumerate(ids):
                    if i>=groups[gid][f]:extra.append(dict(run=rid,family=family,automatic_node_id=nid,type=df.iloc[0].type,factory=f,instance_slot=i+1,status='extra relative to Manual; not necessarily wrong under prompt'))
            # Sensitivity: one binary decision per factory, ignoring multiplicity.
            fs=sorted(caps);yt=np.array([int(groups[gid][f]>0) for f in fs]);yp=np.array([int(c[f]>0) for f in fs])
            sensitivity.append(dict(run=rid,family=family,candidate_factory_types=len(fs),Accuracy=accuracy_score(yt,yp),F1=f1_score(yt,yp),MCC=matthews_corrcoef(yt,yp),scope='type presence only; duplicate counts ignored; sensitivity analysis'))
    save(metrics,'per_run_metrics.csv');save(slots,'candidate_slot_predictions.csv');save(universe_rows,'fixed_candidate_universe.csv');save(manual_map,'manual_node_checklist.csv');save(extra,'extra_node_checklist.csv');save(sensitivity,'type_presence_sensitivity.csv')
    m=pd.DataFrame(metrics);summ=[];ss=[]
    for family,g in m.groupby('family',sort=False):
        for metric in ['Accuracy','F1','MCC','Precision','Recall']:
            mean=g[metric].mean();sd=g[metric].std(ddof=1);se=sd/np.sqrt(len(g));summ.append(dict(family=family,metric=metric,n_runs=len(g),mean=mean,SD=sd,SE=se,mean_plus_minus_SE=f'{mean:.4f} ± {se:.4f}',unit='one saved generated workflow; independence requires generation protocol'))
    for family,g in pd.DataFrame(sensitivity).groupby('family',sort=False):
        for metric in ['Accuracy','F1','MCC']:ss.append(dict(family=family,metric=metric,n_runs=len(g),mean=g[metric].mean(),SE=g[metric].std(ddof=1)/np.sqrt(len(g))))
    save(summ,'mean_SE_summary.csv');save(ss,'type_presence_mean_SE.csv');summary=pd.DataFrame(summ)
    # Manual inventory is the complete mandatory list, not a filtered core.
    required=inv[inv.run.str.startswith('GT')].copy();required.to_csv(OUT/'all_manual_required_nodes.csv',index=False,encoding='utf-8-sig')
    figdir=OUT/'figures';figdir.mkdir(exist_ok=True);plt.rcParams.update({'font.size':10,'svg.fonttype':'none','axes.spines.top':False,'axes.spines.right':False})
    fig,axs=plt.subplots(1,3,figsize=(11,4.4))
    for ax,metric in zip(axs,['Accuracy','F1','MCC']):
        for i,(fam,color) in enumerate([('Survival','#087f8c'),('Classification','#b46b3b')]):
            y=m[m.family==fam][metric].to_numpy();r=summary[(summary.family==fam)&(summary.metric==metric)].iloc[0]
            ax.scatter(i+np.linspace(-.12,.12,len(y)),y,color=color,alpha=.6,s=28);ax.errorbar(i,r['mean'],yerr=r.SE,fmt='o',color='black',capsize=6,lw=2)
        ax.set_xticks([0,1],['Survival','Classification']);ax.set_xlim(-.5,1.5);ax.set_title(metric+' (mean ± SE)');ax.set_ylim((-1,1.05) if metric=='MCC' else (0,1.05));ax.axhline(0,color='#aaa',lw=.7)
    fig.suptitle('All-Manual node instance matching: 10 generated workflows per task\nAccuracy/MCC are conditional on fixed observed candidate slots (17 / 65).',fontsize=11);fig.tight_layout(rect=(0,0,1,.86))
    for ext in ['png','svg','pdf']:fig.savefig(figdir/f'01_manual_node_mean_SE.{ext}',dpi=220,bbox_inches='tight')
    plt.close(fig)
    # Capture the supplied prompts and distinguish requirements from Manual identity.
    cls_prompt='Construct and Execute a Multi-Classifier Machine Learning Optimization Workflow. Use existing modules without Python Scripts. Include data preprocessing, RF, SVM, LR and CatBoost training, hyperparameter optimization, cross-validation, model comparison, selection of the best-performing classifier and final evaluation on an independent test set. Dataset: sklearn.datasets.load_breast_cancer (Wisconsin Diagnostic); target 1=malignant, 0=benign.'
    surv_prompt='Construct and Execute a Complete Survival Analysis Workflow in R. Load survival::lung. Retain time/status/age/sex/ph.ecog; remove missing observations in those variables; retain positive times and valid event/sex indicators; recode death=1/censored=0; sex as Male/Female categorical levels. Summarize cleaned n/events/censored. Estimate sex-stratified KM curves and both-group plot; two-sided log-rank statistic and p-value. Cox: age+sex+ph.ecog; coefficients, HR, 95% CI and p-values; forest plot. Schoenfeld PH tests including GLOBAL and diagnostic plots.'
    (OUT/'provided_prompts_normalized.txt').write_text('Classification prompt (normalized from user message)\n'+cls_prompt+'\n\nSurvival prompt (normalized from user message)\n'+surv_prompt,encoding='utf-8')
    protocol={'mandatory_node_definition':'Every node instance in the supplied Manual workflow; no core-node filtering','references':{'Survival':'Task1_NPPManual/Task.npp','Classification':'Task2_NPPManual/Task_MLO.npp'},'matching':'exact fully qualified factory class; repeated instances counted; IDs/layout ignored; no inferred functional aliases','positive_class':'Manual-required factory-instance slot','candidate_universe':'For each task, union of Manual and all ten generated workflow factory classes; capacity per factory = maximum observed multiplicity; fixed across runs. Data-derived bounded benchmark, not full NPP catalogue.','metrics':{'Accuracy':'(TP+TN)/(TP+TN+FP+FN)','F1':'2TP/(2TP+FP+FN), binary Manual-required class','MCC':'(TP*TN-FP*FN)/sqrt((TP+FP)(TP+FN)(TN+FP)(TN+FN))','SE':'sample SD with ddof=1 divided by sqrt(10); calculated across run-level metrics, never pooled confusion matrices'},'negative_MCC':'preserved without clipping; refers to strict Manual slot agreement, not analytical or scientific correctness','prompt_status':'both supplied; node mandatory scope explicitly set by user to all Manual nodes','requirements_not_specified_in_classification_prompt':['80/20 versus 75/25 split','fixed search grids','specific number of CV folds'],'additional_validation':'Port graph, data provenance, parameter correctness and execution replay remain distinct outcomes.'}
    (OUT/'evaluation_protocol.json').write_text(json.dumps(protocol,ensure_ascii=False,indent=2),encoding='utf-8')
    # Standalone revised report, replacing the earlier core-only primary endpoint.
    doc=Document();sec=doc.sections[0];sec.left_margin=sec.right_margin=Inches(.7)
    normal=doc.styles['Normal'];normal.font.name='Calibri';normal.font.size=Pt(10);normal._element.rPr.rFonts.set(qn('w:eastAsia'),'Microsoft YaHei');blocks=[]
    def h(t,l=1):doc.add_heading(t,l);blocks.append(f'<h{max(1,l)}>{html.escape(t)}</h{max(1,l)}>')
    def p(t):doc.add_paragraph(t);blocks.append('<p>'+html.escape(t)+'</p>')
    def table(df):
        tb=doc.add_table(rows=1,cols=len(df.columns));tb.style='Light Shading Accent 1'
        for c,v in zip(tb.rows[0].cells,df.columns):c.text=str(v)
        for _,r in df.iterrows():
            for c,v in zip(tb.add_row().cells,r):c.text='—' if pd.isna(v) else f'{v:.4f}' if isinstance(v,float) else str(v)
        blocks.append('<div class="wide">'+df.to_html(index=False,border=0,float_format=lambda x:f'{x:.4f}',na_rep='—')+'</div>')
    h('以全部 Manual 节点为必需项的生成准确性评估',0)
    p('2026-10-29｜主结果：节点生成 Accuracy、F1、MCC 的 mean ± SE；模型预测 Accuracy 保持为次要结果。')
    h('1. 本版评估范围')
    p('按用户最新要求，必需节点严格以人工 Manual 为准：生存任务 13 个节点、分类任务 31 个节点，包括数据源、预处理、模型、图形、收集器、汇总及报告节点，全部进入主评估，不再只考核此前的 5/17 节点核心子图。每类任务有 10 个自动工作流，每次生成是一个统计单位。分类 Task20–29 已由用户确认全新生成；生存任务的同条件独立生成细节仍需日志核对。')
    p('节点匹配使用完整 factory 类名和重复实例数量，忽略 ID、位置、布局和版本号。一个 Manual 中有 4 个 Prediction，就需要生成 4 个同型节点才算数量齐全。功能近似但工厂不同的节点不自动合并。例如 Task22 的 Joiner3 来自已弃用的 Npp.Core.Example 工厂，与 Manual 的 Npp.Base Joiner3 分开计数；兼容层 AppendedRowsWebUI 也不直接替代 Manual AppendedRows。逐节点对应只证明类型/数量匹配，不证明连接位置或执行结果正确。')
    h('2. Accuracy 与 MCC 的负类和分母')
    p('只有 Manual 清单就只有必需正类，不能直接得到 TN，也不能据此唯一确定常规 Accuracy 或 MCC。本版提供一个明确且可复算的闭集口径：每个任务固定使用 Manual 与全部 10 次生成中出现过的工厂类型；每个工厂分配的候选实例数等于这 11 个工作流中的最大重复数。生存任务形成 17 个候选槽（13 正类、4 负类），分类任务形成 65 个候选槽（31 正类、34 负类）。同任务每次运行都用同一分母，不能每次用不同的 GT∪当前生成集合。')
    p('这是根据已观察数据构建的有限候选基准，不是完整 NPP 节点库，更不能外推为整个平台的节点准确率。Accuracy 和 MCC 对负类全集敏感，因此报告同时保留 TN 无关的 F1、Precision、Recall，并提供只比较工厂是否出现的敏感性结果。后续如提供独立冻结的任务候选节点清单，应在同一清单上重新计算 Accuracy/MCC。当前候选空间及逐槽标签全部导出，负类没有被隐藏或随运行增加。')
    p('TP=Manual 必需且生成的节点实例；FN=Manual 必需但缺失的实例；FP=相对 Manual 多出的实例；TN=在固定候选空间中既非 Manual 必需、也未生成的实例。FP 的名称只表示严格参考清单外的节点，不代表它在科学任务中一定多余或错误。例如 prompt 要求的森林图若不在 Manual 中，生成该节点仍会在严格 Manual 指标中记作额外节点；prompt 合规性需单独解释。')
    h('3. 计算方法与主结果')
    p('Accuracy=(TP+TN)/N；F1=2TP/(2TP+FP+FN)，以 Manual 必需节点为正类；MCC=(TP×TN−FP×FN)/√[(TP+FP)(TP+FN)(TN+FP)(TN+FN)]。每次生成先计算指标，再在同任务的 10 次运行上计算 mean、样本 SD（ddof=1）、SE=SD/√10。不合并 10 次混淆矩阵后再计算汇总指标，也不把节点当作独立实验单位。')
    primary=summary[summary.metric.isin(['Accuracy','F1','MCC'])].pivot(index='family',columns='metric',values='mean_plus_minus_SE').reset_index();table(primary)
    doc.add_picture(str(figdir/'01_manual_node_mean_SE.png'),width=Inches(6.6));blocks.append('<img src="figures/01_manual_node_mean_SE.png">')
    p('图：每个点是一份生成工作流，黑点和误差线为均值 ± SE。MCC 的负值保留原值。SE 描述这些运行间的变异；很小的 SE 不能证明结果正确，也不能消除系统性缺失或额外节点。由于候选空间是观察数据导出的，Accuracy/MCC 均应带上述闭集限定。')
    table(m[['run','manual_nodes','generated_nodes','TP','FP','FN','TN','Accuracy','F1','MCC']])
    h('4. 节点完整性与指标解释')
    p('按全部 Manual 清单，两类任务均没有一次生成覆盖所有 Manual 节点。此前“分类 17 个核心角色均一致”的发现仍成立，但它只是局部结构结果，不能代替 31 个 Manual 节点的完整恢复率。大量导出、汇总或替代实现可以保持相同分析内核，却降低严格 Manual 的全节点一致性；本版按要求如实反映这一差异，不通过删除 Manual 节点或更改负类分母提高分数。')
    missing=pd.DataFrame(manual_map).query("status == 'missing'").groupby(['family','type']).agg(missing_instances=('manual_node_id','size'),runs_with_missing=('run','nunique')).reset_index();table(missing)
    p('详细文件 manual_node_checklist.csv 为每次生成逐一列出所有 Manual 节点的 present/missing；extra_node_checklist.csv 列出每个额外节点。相同类型的实例按数量一对一匹配，实例序号不代表 ID 或方法位置等价。连接、上游数据、参数和执行状态继续作为独立核验维度，不能由这些节点选择指标替代。')
    h('5. 两个 prompt 到位后的判定修正')
    p('分类 prompt 明确要求 WDBC、malignant=1、benign=0、RF/SVM/LR/CatBoost、预处理、调参、CV、比较、选模及独立测试评估，并禁止 Python Script。它没有规定必须 80/20 划分、指定搜索网格或某个固定 CV 折数。因此自动 75/25 与 Manual 80/20 是参考设置差异，不直接认定违反 prompt；搜索范围不同也应同样处理。此前将这些内容标为“待 prompt 判定”的部分，本版据实际 prompt 作此澄清。')
    p('人工分类 Manual 仍使用 Wisconsin Original（699×9），自动分类使用 WDBC（569×30）；人工参考在数据上与此次分类 prompt 不一致。按用户要求，Manual 仍决定必需节点清单，但严格 Manual 节点相似性、prompt 合规性与分析数值等价性是三种不同问题。这里不再用两种数据的预测 Accuracy 给工作流排名，也不通过修改人工 GT 来改变本次分母。')
    p('生存 prompt 还要求二分类事件、Male/Female 因子、清洗汇总、log-rank 统计量与 p、Cox 完整统计量、森林图及 PH 全局检验。它允许 R 编程，没有分类任务的“禁 Python Script”之外的一般禁脚本要求。Manual 没有显式包含的必需功能应在 prompt 合规表中另外标记，不擅自加入本次 Manual 必需节点集；生成的额外节点不能仅凭 FP 标签认定方法错误。')
    p('重放一致性、错误恢复、输入扰动稳健性仍需要执行实验。模型预测 Accuracy、F1、MCC 若后续汇总，必须与本报告的“节点生成指标”分表命名，且先对齐数据和分割。本版没有修改或重新运行原始工作流。')
    h('6. 论文可用方法描述')
    english='All node instances in each manually constructed workflow were treated as reference-required items. Node matching used fully qualified factory classes and preserved multiplicity, while node identifiers and layout were ignored. For each task, a bounded candidate universe was fixed from the union of the reference and ten observed generated workflows, with the maximum observed multiplicity defining each factory’s instance capacity. Accuracy and Matthews correlation coefficient were conditional on this observed candidate universe; positive-class F1, precision, and recall were also retained. Metrics were calculated separately for each generated workflow and summarized as the mean and standard error across ten runs, with SE = sample SD / sqrt(10). These measures evaluate strict reference-inventory agreement, rather than execution correctness, prompt compliance, or predictive performance.'
    p(english);(OUT/'methods_English.txt').write_text(english,encoding='utf-8')
    h('7. 输出与审计')
    p('Manual_node_metrics.xlsx 汇总主结果、逐次混淆矩阵、全部 Manual 节点验收单、额外节点、固定候选槽、敏感性分析及源文件哈希。主结果 CSV 为 mean_SE_summary.csv，原始运行指标为 per_run_metrics.csv。对每个运行，指标同时由 sklearn 二进制标签计算及 TP/FP/FN/TN 公式重算，数值一致。图件同时提供 PNG/SVG/PDF。')
    doc.save(OUT/'Manual_node_evaluation.docx')
    css='body{max-width:1100px;margin:32px auto;padding:0 24px;font:16px/1.8 system-ui,"Microsoft YaHei",sans-serif;color:#243447}h1,h2{color:#087f8c}.wide{overflow:auto}table{border-collapse:collapse;font-size:13px;width:100%}td,th{padding:8px;border-bottom:1px solid #dce5eb;text-align:left}th{background:#eaf5f5}img{width:100%}'
    (OUT/'Manual_node_evaluation.html').write_text('<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>All-Manual node evaluation</title><style>'+css+'</style>'+''.join(blocks)+'</html>',encoding='utf-8')
    sheets={'Mean and SE':'mean_SE_summary.csv','Per run metrics':'per_run_metrics.csv','Manual checklist':'manual_node_checklist.csv','Extra nodes':'extra_node_checklist.csv','Required Manual nodes':'all_manual_required_nodes.csv','Fixed candidate universe':'fixed_candidate_universe.csv','Slot predictions':'candidate_slot_predictions.csv','Type-only sensitivity':'type_presence_sensitivity.csv','Sensitivity mean SE':'type_presence_mean_SE.csv','Source hashes':'source_manifest.csv','All node metadata':'node_inventory.csv'}
    with pd.ExcelWriter(OUT/'Manual_node_metrics.xlsx',engine='openpyxl') as writer:
        pd.DataFrame([['Ground truth','全部 Manual 节点：Survival 13；Classification 31'],['正类','Manual 必需工厂实例槽'],['负类全集','任务内 Manual+十次生成固定观察候选槽；17/65；不是完整节点库'],['主结果','逐运行二进制 Accuracy、正类 F1、MCC；10次运行 mean±SE'],['匹配规则','完整工厂名+数量；不自动合并弃用/兼容实现；不使用节点ID或布局'],['范围限制','节点清单一致性；不等于 prompt 合规、执行正确或预测质量'] ],columns=['项目','定义']).to_excel(writer,sheet_name='Read me',index=False)
        for sheet,name in sheets.items():pd.read_csv(OUT/name).to_excel(writer,sheet_name=sheet,index=False)
        for ws in writer.book.worksheets:
            ws.freeze_panes='A2';ws.auto_filter.ref=ws.dimensions
            for c in ws[1]:c.font=Font(color='FFFFFF',bold=True);c.fill=PatternFill('solid',fgColor='087F8C')
            for col in ws.columns:ws.column_dimensions[col[0].column_letter].width=min(65,max(14,max(len(str(c.value or '')) for c in list(col)[:80])+2))
            for row in ws.iter_rows(min_row=2):
                for c in row:
                    if isinstance(c.value,float):c.number_format='0.000000'
    print(primary.to_string(index=False));print('Saved Manual-all-node evaluation, candidate universe, checklists and mean/SE workbook.')
if __name__=='__main__':sys.stdout.reconfigure(encoding='utf-8');main()
