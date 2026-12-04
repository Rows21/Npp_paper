"""Independent small-graph GED checks and source/workbook validation."""
from pathlib import Path
import json,hashlib,math
import numpy as np
import pandas as pd
import networkx as nx
from openpyxl import load_workbook
from docx import Document
from workflow_graph_measurements import ROOT,OUT,graph,ged,mapping_cost,edge_list

checks=[]
def check(label,condition):
    if not condition:raise AssertionError(label)
    checks.append(label)
def tiny(labels,es):
    g=nx.DiGraph()
    for n,label in enumerate(labels):g.add_node(n,factory=label,type=label,role=(label,()))
    for u,v,p in es:
        if g.has_edge(u,v):g[u][v]['ports'].append(p)
        else:g.add_edge(u,v,ports=[p])
    return g
def nx_cost(a,b):
    aa=nx.DiGraph();bb=nx.DiGraph()
    for dest,src in [(aa,a),(bb,b)]:
        dest.add_nodes_from((n,{'factory':d['factory']}) for n,d in src.nodes(data=True))
        for u,v,d in src.edges(data=True):
            assert len(d['ports'])==1;dest.add_edge(u,v,port=d['ports'][0])
    return nx.graph_edit_distance(aa,bb,node_subst_cost=lambda x,y:int(x['factory']!=y['factory']),edge_subst_cost=lambda x,y:int(x['port']!=y['port']))
def main():
    pairs=[
      (tiny(['A','B'],[(0,1,(1,1))]),tiny(['A','B'],[(0,1,(1,1))])),
      (tiny(['A','B'],[(0,1,(1,1))]),tiny(['A','B'],[(0,1,(2,1))])),
      (tiny(['A','B'],[(0,1,(1,1))]),tiny(['A','C'],[(0,1,(1,1))])),
      (tiny(['A','B'],[(0,1,(1,1))]),tiny(['A','B'],[])),
      (tiny(['A','B'],[(0,1,(1,1))]),tiny(['A','B'],[(1,0,(1,1))])),
      (tiny(['A','B'],[(0,1,(1,1))]),tiny(['A','B','C'],[(0,1,(1,1))]))]
    rng=np.random.default_rng(20261029)
    for _ in range(8):
        gs=[]
        for count in [3,4]:
            labels=[str(x) for x in rng.integers(0,3,size=count)];es=[(u,v,(int(rng.integers(1,3)),1)) for u in range(count) for v in range(u+1,count) if rng.random()<.4];gs.append(tiny(labels,es))
        pairs.append(tuple(gs))
    for i,(a,b) in enumerate(pairs):
        r=ged(a,b,time_limit=5);expected=nx_cost(a,b)
        check(f'small graph {i+1}: MILP GED equals independent NetworkX optimum',r['exact'] and r['upper']==expected and r['lower']==expected)
        check(f'small graph {i+1}: returned node mapping constructs the claimed edit cost',mapping_cost(a,b,r['mapping'])==r['upper'])
    a=tiny(['A','B'],[(0,1,(1,1)),(0,1,(3,2))]);b=tiny(['A','B'],[(0,1,(1,1))]);r=ged(a,b,5)
    check('parallel port-edge deletion costs exactly one',r['exact'] and r['upper']==1)
    check('empty graph base case has correct node-plus-edge edit count',ged(nx.DiGraph(),a,5)['upper']==4)
    m=pd.read_csv(OUT/'full_graph_metrics.csv');check('all twenty full graphs are represented',len(m)==20 and m.run.nunique()==20)
    check('every reported GED is certified exact',m.ged_exact.all() and (m.ged_lower==m.ged_upper).all() and (m.ged==m.ged_upper).all())
    check('normalization uses full node and port-edge counts',np.array_equal(m.ged_normalization_base,m.nodes+m.manual_nodes+m.port_connections+m.manual_port_connections))
    for k in ['node_multiset_jaccard','directed_port_signature_jaccard','reachability_signature_jaccard','normalized_ged_upper']:check(k+' lies in [0,1]',m[k].between(0,1).all())
    node=pd.read_csv(ROOT/'analysis/manual_node_metrics_20261029/node_inventory.csv');edge=pd.read_csv(ROOT/'analysis/node_study_20261029/edge_inventory.csv')
    for rid,r in json.loads((OUT/'ged_cache.json').read_text()).items():
        gid='GT_1' if int(rid.split('_')[1])<20 else 'GT_2';a=graph(gid,node,edge);b=graph(rid,node,edge);mapping={int(k):v for k,v in r['result']['mapping'].items()}
        check(rid+': final GED mapping is one-to-one and its edit path attains the upper bound',len(set(mapping.values()))==len(mapping) and mapping_cost(a,b,mapping)==r['result']['upper'])
    src=pd.read_csv(ROOT/'analysis/manual_node_metrics_20261029/source_manifest.csv')
    for r in src.itertuples():check(r.run+': source archive hash unchanged',hashlib.sha256((ROOT/r.path).read_bytes()).hexdigest()==r.sha256)
    summary=pd.read_csv(OUT/'graph_metric_summary.csv')
    for r in summary.itertuples():
        if r.metric in m.columns:vals=m.loc[m.family==r.family,r.metric].to_numpy()
        elif r.metric=='labelled_GED':vals=m.loc[m.family==r.family,'ged'].to_numpy()
        elif r.metric=='normalized_labelled_GED':vals=m.loc[m.family==r.family,'normalized_ged_upper'].to_numpy()
        else:continue
        check(r.family+': '+r.metric+' run mean and sample-SE recompute',np.allclose([vals.mean(),vals.std(ddof=1)/math.sqrt(len(vals))],[r.mean,r.SE],atol=1e-12))
    wb=load_workbook(ROOT/'analysis/End_to_end_time_template.xlsx');check('time workbook has both tasks, Manual time, instructions and summary',{'生存时间','分类时间','人工参考时间','填写说明','自动汇总'}.issubset(wb.sheetnames))
    blank=load_workbook(ROOT/'analysis/End_to_end_time_blank.xlsx')
    check('separate blank time workbook has forty truly blank timing inputs',all(blank[name][f'{col}{r}'].value is None for name in ['生存时间','分类时间'] for col in ['C','E'] for r in range(2,12)))
    from analyze_end_to_end_times import arithmetic_seconds
    recorded=pd.read_csv(OUT/'end_to_end_times.csv');prov=json.loads((OUT/'time_input_provenance.json').read_text(encoding='utf-8'))
    check('all forty user times retained with positive arithmetic values',len(recorded)==40 and (recorded.seconds>0).all())
    for r in recorded.itertuples():check(r.platform+' '+r.run_id+': time reconstructs from unchanged input cell',math.isclose(arithmetic_seconds(wb[r.source_sheet][r.source_cell].value),r.seconds,abs_tol=1e-10))
    check('user-filled time source not modified by analysis',hashlib.sha256((ROOT/'analysis/End_to_end_time_template.xlsx').read_bytes()).hexdigest()==prov['source_sha256'])
    check('SE and mean-time ratio are spreadsheet formulas',wb['自动汇总']['F2'].data_type=='f' and wb['自动汇总']['B9'].data_type=='f')
    check('time workbook requests recalculation on opening',wb.calculation.fullCalcOnLoad)
    gw=load_workbook(OUT/'Graph_measurements.xlsx',read_only=True);check('graph workbook includes per-run results, definitions and mappings',{'Full graph metrics','Definitions','GED node mappings','Source hashes'}.issubset(gw.sheetnames))
    check('graph/time report readable with two statistical figures',len(Document(OUT/'Workflow_graph_measurements.docx').inline_shapes)==2)
    (OUT/'verification_results.json').write_text(json.dumps({'passed':len(checks),'checks':checks},ensure_ascii=False,indent=2),encoding='utf-8')
    print(f'{len(checks)} independent GED, edit-path, full-graph, source, SE and workbook checks passed.')
if __name__=='__main__':main()
