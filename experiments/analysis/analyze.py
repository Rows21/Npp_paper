"""Generate descriptive, evidence-linked comparisons; no source-model execution."""
from pathlib import Path
import json, re, hashlib, sys
import numpy as np
import pandas as pd
from scipy.stats import chi2
from sklearn.metrics import roc_auc_score, accuracy_score, f1_score, precision_score, recall_score, confusion_matrix
from statsmodels.duration.hazard_regression import PHReg
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image, ImageOps, ImageDraw

ROOT=Path(__file__).resolve().parents[1]; OUT=ROOT/'analysis'
FIG=OUT/'figures'; FIG.mkdir(exist_ok=True)
def read(p):return pd.read_csv(p)
def save(d,name):d.to_csv(OUT/name,index=False,encoding='utf-8-sig')
def canonical(d):
    d=d.copy(); d.columns=[str(x).lower() for x in d.columns]
    e=d['event'] if 'event' in d else d['status']
    if e.max()>1:e=e.eq(2).astype(int)
    s=d['sex'].astype(str).str.lower(); female=s.isin(['female','2','2.0']).astype(int)
    q=pd.DataFrame({'time':d.time,'event':e,'age':d.age,'female':female,'ph.ecog':d['ph.ecog']}).astype(float)
    return q
def fingerprint(d):
    cols=list(d.columns);s=d.sort_values(cols).to_csv(index=False,float_format='%.10g')
    return hashlib.sha256(s.encode()).hexdigest()
def logrank(d):
    t=d.time.to_numpy();e=d.event.to_numpy();g=d.female.to_numpy();oe=0.;var=0.
    for x in np.unique(t[e==1]):
        risk=t>=x;event=(t==x)&(e==1);n=risk.sum();n1=g[risk].sum();de=event.sum();d1=g[event].sum()
        oe+=d1-de*n1/n
        if n>1:var+=n1*(n-n1)*de*(n-de)/(n*n*(n-1))
    stat=oe**2/var;return float(stat),float(chi2.sf(stat,1))
def main():
    inv=read(OUT/'artifact_inventory.csv');runs=read(OUT/'run_audit.csv');codes=read(OUT/'code_inventory.csv')
    surv=[];cohorts=[];ph=[]
    for arm in ['NPP','Codex','NPPManual']:
      ids=range(10,20) if arm!='NPPManual' else [1]
      for t in ids:
        rid=f'{arm}_{t}';paths=[ROOT/p for p in inv.loc[(inv.arm==arm)&(inv.task==t)&(inv.ext=='.csv'),'path']]
        if arm=='NPPManual':paths+=list((OUT/'embedded_tables'/rid).glob('*.csv'))
        tables=[(p,read(p)) for p in paths]
        cp,cd=next((p,d) for p,d in tables if 'MCOX_Coeff' in p.name or ('hazard_ratio' in d and 'coefficient' in d))
        if arm=='Codex':dp,dd=next((p,d) for p,d in tables if 'cleaned_lung' in p.name)
        else:dp,dd=next((p,d) for p,d in tables if 'DownStream' in p.name and ('MCOX' not in p.name) and {'time','age','sex','ph.ecog'}.issubset(d.columns))
        d=canonical(dd)
        cohorts.append(dict(run=rid,arm=arm,task=t,n=len(d),events=int(d.event.sum()),cohort_sha256=fingerprint(d),source=str(dp.relative_to(ROOT))))
        if arm=='Codex':mapping={'term':'term','coefficient':'coefficient','hazard_ratio':'hr','p_value':'p'}
        else:mapping={'Rowname':'term','Coefficient':'coefficient','HazardRatio(HR)':'hr','Pvalue':'p','HR_Lower':'lo','HR_Upper':'hi'}
        for k in ['ci_lower_95','lower_95','conf_low_95']:mapping[k]='lo'
        for k in ['ci_upper_95','upper_95','conf_high_95']:mapping[k]='hi'
        cd=cd.rename(columns=mapping)
        for _,row in cd.iterrows():
            term=str(row['term']);coef=float(row.coefficient);hr=float(row.hr);lo=float(row.lo);hi=float(row.hi)
            if term=='sexMale':coef=-coef;hr,lo,hi=1/hr,1/hi,1/lo
            term='Female vs Male' if term.startswith('sex') else term
            surv.append(dict(run=rid,arm=arm,task=t,term=term,coefficient=coef,hr=hr,lo=lo,hi=hi,p=float(row.p),source=str(cp.relative_to(ROOT))))
        pp,pd_=next((p,d) for p,d in tables if 'phtestrestable' in p.name or 'proportional_hazards_tests' in p.name or p.name=='ph_tests.csv')
        for _,row in pd_.iterrows():
            vals=row.to_dict();ph.append(dict(run=rid,arm=arm,task=t,term=vals.get('term',vals.get('VariableName')),p=vals.get('p',vals.get('p_value')),source=str(pp.relative_to(ROOT))))
    s=pd.DataFrame(surv);co=pd.DataFrame(cohorts);ph=pd.DataFrame(ph)
    save(s,'survival_harmonized.csv');save(co,'survival_cohorts.csv');save(ph,'survival_ph_tests.csv')
    pairs=[]
    for t in range(10,20):
        a=s[(s.arm=='NPP')&(s.task==t)].set_index('term');b=s[(s.arm=='Codex')&(s.task==t)].set_index('term')
        e=(a[['coefficient','hr','lo','hi','p']]-b[['coefficient','hr','lo','hi','p']]).abs()
        pairs.append(dict(task=t,max_absolute_difference=e.to_numpy().max(),all_within_1e_8=bool((e.to_numpy()<1e-8).all()),same_cohort=co.loc[co.run==f'NPP_{t}','cohort_sha256'].iloc[0]==co.loc[co.run==f'Codex_{t}','cohort_sha256'].iloc[0]))
    save(pd.DataFrame(pairs),'survival_agreement.csv')
    raw=read(next((OUT/'embedded_tables/NPPManual_1').glob('*StatisticalSample*')))
    refs=[];refcoef=[]
    for label,raw2 in [('required_variables_complete',raw[['time','status','age','sex','ph.ecog']].dropna()),('all_variables_complete',raw.dropna())]:
        d=canonical(raw2);fit=PHReg(d.time,d[['age','female','ph.ecog']],status=d.event,ties='efron').fit(disp=0)
        stat,p=logrank(d);refs.append(dict(cohort=label,n=len(d),events=int(d.event.sum()),logrank_chisq=stat,logrank_p=p))
        for term,coef,ci,pv in zip(['age','Female vs Male','ph.ecog'],fit.params,fit.conf_int(),fit.pvalues):
            refcoef.append(dict(cohort=label,term=term,coefficient=coef,hr=np.exp(coef),lo=np.exp(ci[0]),hi=np.exp(ci[1]),p=pv))
    save(pd.DataFrame(refs),'independent_survival_cohorts.csv');save(pd.DataFrame(refcoef),'independent_cox_check.csv')
    # Code inventory is the frozen retrospective snapshot, before the new baseline rerun.
    code_rows=[]
    for _,r in runs.iterrows():
        g=codes[codes.run==r.run].copy()
        mask=g.location.str.lower().str.contains(r'test_|verify|[\\/]tests[\\/]|\.diagnostics',regex=True)
        code_rows.append(dict(run=r.run,arm=r.arm,task=r.task,family=r.family,all_saved_sloc=int(g.sloc.sum()),primary_saved_sloc=int(g.loc[~mask,'sloc'].sum()),scope='application scripts; library internals excluded; comments/blanks excluded'))
    code=pd.DataFrame(code_rows);save(code,'code_comparison.csv')
    # Exact-data baseline comparison requested in the follow-up.
    npppaths=sorted((ROOT/'Task2_NPPManual').rglob('Table_0001.csv'))
    npp=read(npppaths[0]).set_index('metric')
    names={'Logistic_Classifier':'LogisticRegression','RF_Classifier':'RandomForest','SVM_Classifier':'SVM','CB_Classifier':'CatBoost'}
    rows=[]
    for orig,name in names.items():
        for met in npp.index:rows.append(dict(arm='NPPManual',classifier=name,metric=met,value=float(npp.loc[met,orig]),source=str(npppaths[0].relative_to(ROOT))))
    for arm,folder in [('ManualCode_fold_safe','results_wisconsin_original'),('ManualCode_npp_compatible','results_wisconsin_npp_compatible')]:
        p=ROOT/'TASK2GT'/folder/'model_comparison.csv';df=read(p)
        aliases={'accuracy':'test_accuracy','f1_weighted':'test_f1_weighted','precision_weighted':'test_precision_weighted','recall_weighted':'test_recall_weighted','roc_auc_weighted':'test_auc'}
        for _,r in df.iterrows():
            for met,col in aliases.items():rows.append(dict(arm=arm,classifier=r.classifier,metric=met,value=float(r[col]),source=str(p.relative_to(ROOT))))
    wis=pd.DataFrame(rows);save(wis,'wisconsin_comparison_long.csv')
    wide=wis.pivot(index=['classifier','metric'],columns='arm',values='value').reset_index()
    for arm in ['ManualCode_fold_safe','ManualCode_npp_compatible']:
        wide[f'NPP_minus_{arm}']=wide.NPPManual-wide[arm]
    save(wide,'wisconsin_comparison.csv')
    # Verify all reported new-run metrics directly from saved per-case predictions.
    validation=[]
    for folder in ['results_wisconsin_original','results_wisconsin_npp_compatible']:
        path=ROOT/'TASK2GT'/folder;pred=read(path/'all_model_test_predictions.csv');mt=read(path/'model_comparison.csv').set_index('classifier')
        split=read(path/'split_assignments.csv')
        assert len(split)==699 and (split.partition=='test').sum()==140
        assert not set(split.loc[split.partition=='test','original_row_index'])&set(split.loc[split.partition=='train','original_row_index'])
        for name,g in pred.groupby('classifier'):
            y=g.actual_malignant;yp=g.predicted_malignant;pr=g.p_malignant
            checks={'test_accuracy':accuracy_score(y,yp),'test_auc':roc_auc_score(y,pr),'test_f1_weighted':f1_score(y,yp,average='weighted'),'test_precision_weighted':precision_score(y,yp,average='weighted'),'test_recall_weighted':recall_score(y,yp,average='weighted')}
            delta=max(abs(float(mt.loc[name,k])-v) for k,v in checks.items());assert delta<1e-12
            validation.append(dict(run=folder,classifier=name,n_test=len(g),n_malignant=int(y.sum()),max_metric_recalculation_error=delta))
    save(pd.DataFrame(validation),'rerun_validation.csv')
    duplicates=[]
    for p in npppaths:duplicates.append(dict(export=str(p.relative_to(ROOT)),sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
    save(pd.DataFrame(duplicates),'nppmanual_export_hashes.csv')
    # Recover split evidence without loading/executing the serialized estimators.
    from sklearn.model_selection import train_test_split
    source=sorted((ROOT/'Task2_NPPManual').rglob('Table_0002.csv'))[0];raw=read(source)
    train,test=train_test_split(raw,test_size=.2,stratify=raw.Class,random_state=42)
    md=json.loads((OUT/'evidence/NPPManual_2/node_24_MLClassificationLR.json').read_text(encoding='utf-8'))
    stored=json.loads(md['model_entries']['transformedColumns'])[0]['uniqueValues']
    recovered=train.Id.astype(str).drop_duplicates().tolist()[:100]
    split_evidence={'source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),'n':len(raw),'features':9,'missing_Bare.nuclei':int(raw['Bare.nuclei'].isna().sum()),'train':len(train),'test':len(test),'train_ID_prefix100_matches_saved_model_metadata':recovered==stored,'test_classes':test.Class.value_counts().to_dict(),'caveat':'100 unique training IDs match in order; full original NPP split indices/predictions are not exported. This is strong partial verification, not a complete row-level identity proof.'}
    (OUT/'wisconsin_protocol_check.json').write_text(json.dumps(split_evidence,indent=2),encoding='utf-8')
    # WDBC saved runs remain a separate stratum: never mix with Wisconsin Original.
    cls=[]
    for t in range(20,30):
        paths=[ROOT/p for p in inv.loc[(inv.arm=='Codex')&(inv.task==t),'path']]
        p=next(p for p in paths if p.name=='test_predictions.csv' and '.diagnostics' not in str(p))
        d=read(p)
        yc=next(k for k in ['target','y_true','actual','actual_malignant','true_malignant'] if k in d)
        pc=next(k for k in ['prediction','y_pred','predicted','predicted_malignant'] if k in d)
        sc=next(k for k in ['ranking_score','score','malignant_score','probability_malignant','malignant_probability','decision_function','malignant_decision_score'] if k in d)
        cls.append(dict(run=f'Codex_{t}',arm='Codex',task=t,dataset='WDBC',n_test=len(d),accuracy=accuracy_score(d[yc],d[pc]),roc_auc=roc_auc_score(d[yc],d[sc]),f1_malignant=f1_score(d[yc],d[pc]),evidence='recalculated from exported predictions',source=str(p.relative_to(ROOT))))
    specifications={20:('comparison.csv','test_accuracy','test_auc',143),21:('model_comparison_test_set.csv','accuracy','roc_auc',114),23:('model_comparison_ranking.csv','accuracy','roc_auc_weighted',114),24:('model_comparison.csv','Test_Accuracy','Test_ROC_AUC',143),25:('01_model_comparison.csv','test_accuracy','test_roc_auc',114),26:('test_set_comparison.csv','准确率','测试集AUC',114),27:('test_metrics.csv','test_accuracy','test_roc_auc',143),28:('test_metrics.csv','test_accuracy','test_roc_auc',143),29:('model_comparison.csv','Test_Accuracy','Test_ROC_AUC',143)}
    for t,(filename,acc,auc,ntest) in specifications.items():
        p=next(ROOT/p for p in inv.loc[(inv.arm=='NPP')&(inv.task==t),'path'] if Path(p).name==filename)
        d=read(p);r=d.iloc[0]
        cls.append(dict(run=f'NPP_{t}',arm='NPP',task=t,dataset='WDBC',n_test=ntest,accuracy=r[acc],roc_auc=r[auc],evidence='first ranked row from exported comparison; criteria differ by run',source=str(p.relative_to(ROOT))))
    cls.append(dict(run='NPP_22',arm='NPP',task=22,dataset='WDBC',n_test=114,evidence='partial embedded summary: RF/SVM only; no complete four-model ranking recovered',source='analysis/embedded_tables/NPP_22'))
    save(pd.DataFrame(cls),'wdbc_saved_run_metrics.csv')
    linkage=[]
    for p in (ROOT/'reports').rglob('workflow_result_manifest.json'):
        m=json.loads(p.read_text(encoding='utf-8-sig'));t=int(next(x[4:] for x in p.parts if re.fullmatch('Task\\d+',x)))
        present=0;listed=0;nodes_with=0
        for nd in m['Nodes']:
            names=nd.get('Files',[]);nodes_with+=bool(names)
            for name in names:
                listed+=1;target=p.parent/nd['Directory'].rstrip('\\').split('\\')[-1]/name
                present+=target.is_file()
        linkage.append(dict(run=f'NPP_{t}',task=t,nodes=len(m['Nodes']),nodes_with_exported_files=nodes_with,node_export_coverage=nodes_with/len(m['Nodes']),listed_files=listed,locally_resolved_files=present,reported_totalfiles=m.get('TotalFiles'),failed_manifest_entries=len(m.get('Failed',[]))))
    save(pd.DataFrame(linkage),'node_output_linkage.csv')
    n=read(OUT/'node_audit.csv');types=n[n.arm=='NPP'].groupby(['family','node_type']).agg(node_instances=('node_id','count'),runs_present=('run','nunique')).reset_index()
    save(types,'node_type_reuse.csv')
    # Publication-oriented, vector-first figures. They describe saved artifacts, not a controlled trial.
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none'})
    colors={'NPP':'#087f8c','Codex':'#d36b3f','NPPManual':'#087f8c','ManualCode_fold_safe':'#d36b3f','ManualCode_npp_compatible':'#5266a3'}
    def output(fig,name):
        fig.savefig(FIG/f'{name}.png',dpi=240,bbox_inches='tight');fig.savefig(FIG/f'{name}.svg',bbox_inches='tight');fig.savefig(FIG/f'{name}.pdf',bbox_inches='tight');plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,4.5))
    for arm,dx in [('NPP',-.08),('Codex',.08)]:
        a=s[(s.arm==arm)&(s.task==10)].set_index('term').loc[['age','Female vs Male','ph.ecog']]
        y=np.arange(3)+dx;ax.errorbar(a.hr,y,xerr=[a.hr-a.lo,a.hi-a.hr],fmt='o',capsize=4,color=colors[arm],label=arm)
    ax.axvline(1,color='#777',linestyle='--',lw=1);ax.set_yticks(range(3),['Age (per year)','Female vs Male','ECOG (per point)']);ax.set_xlabel('Hazard ratio and 95% CI');ax.set_title('Survival estimates agree after reference-group harmonization\nSame cohort in all 10 saved runs per arm: n = 227, events = 164');ax.legend();fig.tight_layout();output(fig,'01_survival_agreement')
    fig,axs=plt.subplots(1,2,figsize=(11,4.6))
    for arm,i in [('NPP',0),('Codex',1)]:
        a=code[(code.arm==arm)&(code.family=='Survival')];axs[0].scatter(np.full(len(a),i),a.primary_saved_sloc,color=colors[arm],alpha=.65,s=42)
        med=a.primary_saved_sloc.median();axs[0].plot([i-.18,i+.18],[med,med],color='black',lw=2);axs[0].text(i+.21,med,f'{med:g}',va='center')
    axs[0].set_xticks([0,1],['NPP','Codex']);axs[0].set_ylabel('Saved application script lines');axs[0].set_title('A. Survival: script volume (10 runs/arm)');axs[0].set_xlim(-.5,1.6)
    a=runs[runs.arm=='NPP'];axs[1].bar(a.task,a.builtin_share*100,color=['#087f8c' if x=='Survival' else '#5266a3' for x in a.family]);axs[1].set_xticks(a.task,[str(x) for x in a.task],rotation=90);axs[1].set_ylim(0,105);axs[1].set_ylabel('Built-in nodes / all nodes (%)');axs[1].set_xlabel('Saved run ID');axs[1].set_title('B. Native-node coverage varies by workflow');fig.tight_layout();output(fig,'02_script_and_node_coverage')
    fig,axs=plt.subplots(1,2,figsize=(11,4.7));order=['LogisticRegression','RandomForest','SVM','CatBoost'];labels=['LR','RF','SVM','CatBoost']
    arms=['NPPManual','ManualCode_fold_safe','ManualCode_npp_compatible'];alabels=['NPP manual workflow','Manual code: fold-safe','Manual code: NPP-compatible']
    for ax,metric,title in zip(axs,['accuracy','roc_auc_weighted'],['A. Holdout accuracy','B. Holdout ROC-AUC']):
        for i,(arm,label) in enumerate(zip(arms,alabels)):
            a=wis[(wis.arm==arm)&(wis.metric==metric)].set_index('classifier').loc[order]
            ax.bar(np.arange(4)+(i-1)*.24,a.value,width=.23,color=colors[arm],label=label)
        ax.set_xticks(range(4),labels);ax.set_ylim(.9,1.005);ax.set_title(title+' (axis starts at 0.90)');ax.set_ylabel('Score')
    handles,labels_=axs[0].get_legend_handles_labels();fig.legend(handles,labels_,loc='lower center',ncol=3,bbox_to_anchor=(.5,-.04));fig.suptitle('Wisconsin Original: exact local source, 699 rows, 9 predictors\nSingle 140-case holdout; remaining protocol differences are documented');fig.tight_layout(rect=(0,.05,1,.91));output(fig,'03_wisconsin_original_comparison')
    # Screenshot inventory: descriptive evidence only, never count pixel icons as runs.
    pics=sorted((ROOT/'Node generation pictures').glob('*.png'),key=lambda p:int(re.search(r'\d+',p.stem)[0]));w,h=420,310
    canvas=Image.new('RGB',(w*4,h*5),'#f4f6f8');draw=ImageDraw.Draw(canvas)
    for i,p in enumerate(pics):
        im=Image.open(p).convert('RGB');im.thumbnail((w-20,h-40));x=(i%4)*w+(w-im.width)//2;y=(i//4)*h+30;canvas.paste(im,(x,y));draw.text(((i%4)*w+12,(i//4)*h+8),p.stem,fill='#243447')
    canvas.save(FIG/'04_workflow_contact_sheet.jpg',quality=90)
    sr=code[(code.arm=='NPP')&(code.family=='Survival')].primary_saved_sloc
    cr=code[(code.arm=='Codex')&(code.family=='Survival')].primary_saved_sloc
    summary={'retrospective_runs':len(runs),'npp_runs':20,'codex_runs':20,'npp_manual_workflows':2,'original_manual_code_workflows':2,'screenshots':len(pics),'missing_screenshot_tasks':sorted(set(range(10,30))-{int(re.search(r'\d+',p.stem)[0]) for p in pics}),'survival_pairs_agree_at_1e_8':sum(p['all_within_1e_8'] for p in pairs),'survival_max_abs_error':max(p['max_absolute_difference'] for p in pairs),'survival_unique_cohorts':co.cohort_sha256.nunique(),'survival_npp_median_primary_sloc':float(sr.median()),'survival_codex_median_primary_sloc':float(cr.median()),'survival_script_median_reduction_pct':float((1-sr.median()/cr.median())*100),'survival_npp_builtin_node_share_mean':float(runs[(runs.arm=='NPP')&(runs.family=='Survival')].builtin_share.mean()),'npp_workflows_saved_EXECUTED':int(((runs.arm=='NPP')&(runs.workflow_state=='EXECUTED')).sum()),'npp_snapshot_not_EXECUTED_tasks':runs.loc[(runs.arm=='NPP')&(runs.workflow_state!='EXECUTED'),'task'].tolist(),'wisconsin_RF_SVM_compatible_all5_within_5e_7':bool((wide[wide.classifier.isin(['RandomForest','SVM'])]['NPP_minus_ManualCode_npp_compatible'].abs()<5e-7).all()),'inference':'Descriptive retrospective artifact audit; no causal superiority, runtime, cost, success-rate, or full replay claims.'}
    (OUT/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print(json.dumps(summary,indent=2))
if __name__=='__main__':sys.stdout.reconfigure(encoding='utf-8');main()
