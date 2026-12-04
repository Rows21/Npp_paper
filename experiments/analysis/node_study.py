"""ID-invariant workflow comparison against manually constructed NPP references.

Static analysis only: never executes node scripts or unpickles saved estimators.
Writes a fresh study snapshot; the October 26 audit is preserved.
"""
from pathlib import Path
from collections import Counter
from itertools import combinations
import io, json, hashlib, re, tarfile, sys
import xml.etree.ElementTree as ET
import pandas as pd
import numpy as np
import lz4.frame
import networkx as nx
from networkx.algorithms import isomorphism as iso
import pyarrow.ipc as ipc

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'analysis/node_study_20261029';OUT.mkdir(exist_ok=True)
NS={'c':'http://www.decisionlinnc.org/2008/09/XMLConfig'}
CLASSIFIERS={'MLClassificationRF','MLClassificationSVM','MLClassificationLR','MLClassificationCB'}
CLS_CORE=CLASSIFIERS|{'MLTask','MLPrediction','MLEvaluation','MLConfusionMatrix'}
SURV_CORE={'KMSurvivalAnalysis','KMPlot','MultivariateCOXReg','COXRegPHTest','SchoenfeldResidualPlot'}
IGNORE={'transformedColumns','ModelName','Code','mode','enforceExclusion','array-size','pattern','useWildcard','caseSensitive','excludeMatching'}
def direct(e):return {x.get('key'):decode(x.get('value','')) for x in e.findall('c:entry',NS)} if e is not None else {}
def cfg(e,k):return e.find(f"c:config[@key='{k}']",NS)
def decode(s):return re.sub(r'%%(\d{5})',lambda m:chr(int(m[1])),s)
def digest(v):return hashlib.sha256(json.dumps(v,sort_keys=True,ensure_ascii=False,separators=(',',':')).encode()).hexdigest()
def scalar(s):
    x=s.strip()
    if x.lower() in ['true','false']:return x.lower()=='true'
    if x.lower() in ['none','null']:return None
    try:return float(x)
    except ValueError:return x
def normalize_value(k,v):
    # Search candidates are a set; row/column filter ordering is retained elsewhere.
    if k.endswith('_Search'):
        return sorted([scalar(x) for x in v.split(',') if x.strip()],key=lambda x:json.dumps(x,sort_keys=True))
    return scalar(v)
def settings_tree(el):
    if el is None:return {}
    out={}
    for x in el:
        key=x.get('key')
        if x.tag.endswith('entry'):
            if key in ['transformedColumns']:continue
            out[key]=decode(x.get('value',''))
        else:out[key]=settings_tree(x)
    return out
def normalize_tree(v):
    if isinstance(v,dict):return {k:normalize_tree(x) for k,x in v.items() if k!='transformedColumns'}
    if isinstance(v,str):return scalar(v)
    return v
def graph_fingerprint(g,include_params=False):
    # Digest is used only to index candidates; equality is verified by isomorphism.
    node_match=iso.categorical_node_match('label','')
    h=nx.DiGraph()
    for n,d in g.nodes(data=True):
        h.add_node(n,label=d['type']+(':'+d['parameter_digest'] if include_params else ''))
    for u,v,d in g.edges(data=True):h.add_edge(u,v,label=json.dumps(sorted(d['ports'])))
    return nx.weisfeiler_lehman_graph_hash(h,node_attr='label',edge_attr='label',iterations=6)
def graph_equal(a,b,include_params=False):
    if len(a)!=len(b) or a.number_of_edges()!=b.number_of_edges():return False
    def nm(x,y):return x['type']==y['type'] and (not include_params or x['parameter_digest']==y['parameter_digest'])
    return nx.is_isomorphic(a,b,node_match=nm,edge_match=lambda x,y:sorted(x['ports'])==sorted(y['ports']))
def extract(p,rid,family):
    z=tarfile.open(fileobj=io.BytesIO(lz4.frame.decompress(p.read_bytes())));members={m.name:m for m in z.getmembers() if m.isfile()}
    root=ET.fromstring(z.extractfile('workflow.decisionlinnc').read());g=nx.DiGraph();node_rows=[];param_rows=[];edge_rows=[];table_rows=[]
    evidence=OUT/'evidence'/rid;evidence.mkdir(parents=True,exist_ok=True)
    for nd in cfg(root,'nodes'):
        x=direct(nd);n=int(x['id']);name=x['node_settings_file'];nr=ET.fromstring(z.extractfile(name).read());ne=direct(nr)
        typ=ne.get('factory','').split(',')[0].split('.')[-1].removesuffix('NodeFactory');model=cfg(nr,'model');params=direct(model)
        sem={k:normalize_value(k,v) for k,v in params.items() if k not in IGNORE and not k.isdigit()}
        # Retain nested feature selectors, categorical search grids and filters.
        # Ignoring these would incorrectly label unscaled/scaled inputs as identical.
        nested={sub.get('key'):normalize_tree(settings_tree(sub)) for sub in model.findall('c:config',NS)} if model is not None else {}
        sem.update({f'config:{k}':v for k,v in nested.items()})
        sel=[]
        for sub in model.findall('c:config',NS) if model is not None else []:
            vals=direct(sub)
            if 'array-size' in vals:sel.append({'key':sub.get('key'),'values':[vals.get(str(i)) for i in range(int(vals['array-size']))]})
        record=dict(run=rid,family=family,node_id=n,type=typ,state=ne.get('state'),version=ne.get('node-bundle-version'),parameter_digest=digest(sem),model_setting_digest=digest(settings_tree(model)),parameters=sem,raw_parameters=params,selection=sel,port_metadata=settings_tree(cfg(nr,'ports')),annotation=direct(cfg(nr,'nodeAnnotation')).get('text',''))
        g.add_node(n,**record)
        node_rows.append({k:v for k,v in record.items() if k not in ['parameters','raw_parameters','selection','port_metadata']})
        for k,v in sem.items():param_rows.append(dict(run=rid,node_id=n,type=typ,key=k,value=json.dumps(v,ensure_ascii=False,sort_keys=True)))
        (evidence/f'node_{n}_{typ}.json').write_text(json.dumps(record,ensure_ascii=False,indent=2),encoding='utf-8')
    bad=[]
    for c in cfg(root,'connections'):
        x=direct(c);u,v,sp,tp=[int(x[k]) for k in ['sourceID','destID','sourcePort','destPort']]
        edge_rows.append(dict(run=rid,source=u,target=v,source_port=sp,target_port=tp))
        if u not in g or v not in g:bad.append((u,v));continue
        if g.has_edge(u,v):g[u][v]['ports'].append((sp,tp))
        else:g.add_edge(u,v,ports=[(sp,tp)])
    core_types=CLS_CORE if family=='Classification' else SURV_CORE
    core=g.subgraph([n for n,d in g.nodes(data=True) if d['type'] in core_types]).copy()
    # Repeated prediction/evaluation nodes are matched to their upstream model branch.
    for n,d in g.nodes(data=True):
        typ=d['type'];branch=''
        if typ in CLASSIFIERS:branch=typ
        elif typ in {'MLPrediction','MLEvaluation','MLConfusionMatrix'}:
            found=sorted({g.nodes[a]['type'] for a in nx.ancestors(g,n) if g.nodes[a]['type'] in CLASSIFIERS})
            branch='|'.join(found)
        role=typ+('::'+branch if branch else '')
        d['role']=role
        if n in core:core.nodes[n]['role']=role
    dag=nx.is_directed_acyclic_graph(g)
    # Cached tables remain secondary evidence; missing cache is not a failed run.
    for name,m in members.items():
        if not name.endswith(('.dlable','/data.zip')):continue
        b=z.extractfile(m).read()
        if b.startswith(b'ARROW1'):
            df=ipc.open_file(io.BytesIO(b)).read_all().to_pandas()
            dest=OUT/'embedded_tables'/rid/(re.sub(r'[^\w.-]','_',name)+'.csv');dest.parent.mkdir(parents=True,exist_ok=True);df.to_csv(dest,index=False,encoding='utf-8-sig')
            table_rows.append(dict(run=rid,member=name,rows=len(df),columns=len(df.columns),path=str(dest.relative_to(OUT))))
    row=dict(run=rid,family=family,source=str(p.relative_to(ROOT)),source_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),workflow_state=direct(root).get('state'),nodes=len(g),connections=len(edge_rows),unique_edges=g.number_of_edges(),core_nodes=len(core),core_edges=core.number_of_edges(),core_port_connections=sum(len(d['ports']) for _,_,d in core.edges(data=True)),dag=dag,dangling_edges=len(bad),weak_components=nx.number_weakly_connected_components(g),script_nodes=sum(d['type'] in ['RScript','PythonScript'] for _,d in g.nodes(data=True)),executed_nodes=sum(d['state']=='EXECUTED' for _,d in g.nodes(data=True)),core_executed_nodes=sum(d['state']=='EXECUTED' for _,d in core.nodes(data=True)),topology_fingerprint=graph_fingerprint(g),core_topology_fingerprint=graph_fingerprint(core),core_parameter_graph_fingerprint=graph_fingerprint(core,True))
    return dict(id=rid,family=family,g=g,core=core,row=row,nodes=node_rows,params=param_rows,edges=edge_rows,tables=table_rows)
def counts_f1(a,b):
    tp=sum((a&b).values());na=sum(a.values());nb=sum(b.values())
    p=tp/na if na else float('nan');r=tp/nb if nb else float('nan');f=2*tp/(na+nb) if na+nb else 1.
    return p,r,f,tp
def edge_roles(g):
    out=Counter()
    for u,v,d in g.edges(data=True):
        for sp,tp in d['ports']:out[(g.nodes[u]['role'],g.nodes[v]['role'],sp,tp)]+=1
    return out
def dependency_roles(full,core):
    # Functional dependency view: allow intervening nodes, ignore numeric port IDs.
    # Does not establish that intervening scripts preserve data or scientific meaning.
    return Counter((core.nodes[u]['role'],core.nodes[v]['role']) for u in core for v in core if u!=v and nx.has_path(full,u,v))
def write(rows,name):pd.DataFrame(rows).to_csv(OUT/name,index=False,encoding='utf-8-sig')
def run():
    all_=[]
    for t in range(10,30):
        ps=list((ROOT/'reports'/f'Task{t}').rglob('*.npp'))
        if len(ps)!=1:raise ValueError(f'Task{t}: expected one workflow; found {len(ps)}')
        all_.append(extract(ps[0],f'Auto_{t}','Survival' if t<20 else 'Classification'))
    refs={}
    for i in [1,2]:
        x=extract(next((ROOT/f'Task{i}_NPPManual').rglob('*.npp')),f'GT_{i}','Survival' if i==1 else 'Classification');refs[x['family']]=x;all_.append(x)
    comparisons=[];diffs=[];checks=[];matches=[]
    for x in all_[:20]:
        gt=refs[x['family']];a=x['g'];b=gt['g'];ac=x['core'];bc=gt['core']
        np_,nr,nf,tp=counts_f1(Counter(d['type'] for _,d in a.nodes(data=True)),Counter(d['type'] for _,d in b.nodes(data=True)))
        cp,cr,cf,ctp=counts_f1(Counter(d['role'] for _,d in ac.nodes(data=True)),Counter(d['role'] for _,d in bc.nodes(data=True)))
        ep,er,ef,etp=counts_f1(edge_roles(ac),edge_roles(bc))
        dp,dr,df,dtp=counts_f1(dependency_roles(a,ac),dependency_roles(b,bc))
        comparisons.append(dict(run=x['id'],family=x['family'],ground_truth=gt['id'],full_type_precision=np_,full_type_recall=nr,full_type_f1=nf,core_role_precision=cp,core_role_recall=cr,core_role_f1=cf,core_dependency_precision=dp,core_dependency_recall=dr,core_dependency_f1=df,core_port_edge_precision=ep,core_port_edge_recall=er,core_port_edge_f1=ef,core_graph_isomorphic=graph_equal(ac,bc),core_parameter_graph_isomorphic=graph_equal(ac,bc,True)))
        ga={d['role']:d for _,d in bc.nodes(data=True)};aa={d['role']:d for _,d in ac.nodes(data=True)}
        for role in sorted(set(ga)|set(aa)):
            ad=aa.get(role);gd=ga.get(role);matches.append(dict(run=x['id'],family=x['family'],role=role,auto_node=ad['node_id'] if ad else None,gt_node=gd['node_id'] if gd else None,match='matched' if ad and gd else 'extra' if ad else 'missing'))
            if not ad or not gd:continue
            ap=ad['parameters'];gp=gd['parameters']
            for k in sorted(set(ap)|set(gp)):
                eq=k in ap and k in gp and ap[k]==gp[k]
                diffs.append(dict(run=x['id'],family=x['family'],role=role,key=k,auto_value=json.dumps(ap.get(k,'<ABSENT>'),ensure_ascii=False),gt_value=json.dumps(gp.get(k,'<ABSENT>'),ensure_ascii=False),equal=eq,interpretation='configuration difference; correctness depends on task prompt'))
        check=dict(run=x['id'],family=x['family'],no_dangling_edges=x['row']['dangling_edges']==0,acyclic=x['row']['dag'],single_weak_component=x['row']['weak_components']==1,expected_core_roles_present=cr==1,core_ports_equal_gt=ef==1)
        if x['family']=='Classification':
            modelnodes={d['type']:n for n,d in a.nodes(data=True) if d['type'] in CLASSIFIERS}
            prednodes=[n for n,d in a.nodes(data=True) if d['type']=='MLPrediction']
            check['one_classifier_per_type']=len(modelnodes)==4 and sum(d['type'] in CLASSIFIERS for _,d in a.nodes(data=True))==4
            check['four_model_isolated_prediction_branches']=len(prednodes)==4 and all(len([v for v in nx.ancestors(a,n) if a.nodes[v]['type'] in CLASSIFIERS])==1 for n in prednodes)
            tasks=[n for n,d in a.nodes(data=True) if d['type']=='MLTask']
            check['all_classifiers_downstream_of_task']=len(tasks)==1 and all(nx.has_path(a,tasks[0],n) for n in modelnodes.values())
            # Core path exists for each model independent of prediction/evaluation IDs.
            check['all_four_model_to_evaluation_paths']=all(any(a.nodes[v]['type']=='MLEvaluation' for v in nx.descendants(a,n)) for n in modelnodes.values())
        checks.append(check)
    pairwise=[];clusters=[]
    for family in ['Survival','Classification']:
        xs=[x for x in all_[:20] if x['family']==family];representatives={'full':[],'core':[],'core_params':[]}
        for x in xs:
            row=dict(run=x['id'],family=family)
            for view in representatives:
                g=x['g'] if view=='full' else x['core'];ip=view=='core_params';bucket=representatives[view]
                idx=next((i for i,r in enumerate(bucket) if graph_equal(g,r,ip)),None)
                if idx is None:idx=len(bucket);bucket.append(g)
                row[view+'_class']=f'{family[:3]}_{view}_{idx+1}'
            clusters.append(row)
        for x,y in combinations(xs,2):
            _,_,tf,_=counts_f1(Counter(d['type'] for _,d in x['g'].nodes(data=True)),Counter(d['type'] for _,d in y['g'].nodes(data=True)))
            _,_,ef,_=counts_f1(edge_roles(x['core']),edge_roles(y['core']))
            pairwise.append(dict(family=family,run_a=x['id'],run_b=y['id'],full_type_f1=tf,core_port_edge_f1=ef,full_graph_isomorphic=graph_equal(x['g'],y['g']),core_graph_isomorphic=graph_equal(x['core'],y['core']),core_parameter_graph_isomorphic=graph_equal(x['core'],y['core'],True)))
    for name,key in [('node_inventory.csv','nodes'),('parameter_inventory.csv','params'),('edge_inventory.csv','edges'),('embedded_table_index.csv','tables')]:write([r for x in all_ for r in x[key]],name)
    for rows,name in [([x['row'] for x in all_],'run_inventory.csv'),(comparisons,'gt_comparison.csv'),(matches,'node_role_matches.csv'),(diffs,'parameter_comparison.csv'),(checks,'static_contract_checks.csv'),(pairwise,'pairwise_repeatability.csv'),(clusters,'equivalence_classes.csv')]:write(rows,name)
    summaries=[]
    df=pd.DataFrame(comparisons);pw=pd.DataFrame(pairwise);cl=pd.DataFrame(clusters)
    for family in ['Survival','Classification']:
        c=df[df.family==family];p=pw[pw.family==family];cc=cl[cl.family==family]
        summaries.append(dict(family=family,n_workflows=len(c),mean_core_role_f1=c.core_role_f1.mean(),mean_core_port_edge_f1=c.core_port_edge_f1.mean(),core_isomorphic_to_gt=int(c.core_graph_isomorphic.sum()),core_parameters_isomorphic_to_gt=int(c.core_parameter_graph_isomorphic.sum()),full_topology_classes=cc.full_class.nunique(),core_topology_classes=cc.core_class.nunique(),core_parameter_classes=cc.core_params_class.nunique(),pairwise_full_topology_agreement=p.full_graph_isomorphic.mean(),pairwise_core_topology_agreement=p.core_graph_isomorphic.mean(),pairwise_core_parameter_agreement=p.core_parameter_graph_isomorphic.mean()))
    write(summaries,'study_summary.csv')
    invariant_rows=[];risks=[]
    for family in ['Survival','Classification']:
        xs=[x for x in all_[:20] if x['family']==family]
        node_types=set(d['type'] for x in xs for _,d in x['core'].nodes(data=True))
        for typ in sorted(node_types):
            nodes=[d for x in xs for _,d in x['core'].nodes(data=True) if d['type']==typ]
            for key in sorted(set().union(*(set(d['parameters']) for d in nodes))):
                values=Counter(json.dumps(d['parameters'].get(key,'<ABSENT>'),ensure_ascii=False,sort_keys=True) for d in nodes)
                invariant_rows.append(dict(family=family,type=typ,key=key,node_observations=len(nodes),distinct_values=len(values),modal_count=values.most_common(1)[0][1],values=json.dumps(dict(values),ensure_ascii=False)))
    for x in all_[:20]:
        if x['family']!='Classification':continue
        g=x['g'];tasks=[n for n,d in g.nodes(data=True) if d['type']=='MLTask'];norm=[n for n,d in g.nodes(data=True) if d['type']=='Normalizer']
        risky=any(nx.has_path(g,n,t) for n in norm for t in tasks)
        risks.append(dict(run=x['id'],normalizer_before_split=risky,interpretation='potential preprocessing leakage: learned normalization is upstream of train/test split' if risky else 'no upstream Normalizer node observed; not a general leakage-free certificate'))
    write(invariant_rows,'parameter_invariants.csv');write(risks,'preprocessing_order_audit.csv')
    print(pd.DataFrame(summaries).to_string(index=False));print(pd.DataFrame(comparisons).to_string(index=False))
if __name__=='__main__':sys.stdout.reconfigure(encoding='utf-8');run()
