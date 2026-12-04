"""Full-Manual workflow graph metrics, including bounded labelled GED.

GED costs: node insertion/deletion 1; factory substitution 1 (same=0);
port-connection insertion/deletion 1; port-pair substitution 1 (same=0).
Directed parallel port connections are distinct edges. Canvas IDs/layout ignored.
An integer program jointly matches nodes and edges. Time-limited results retain
both a feasible edit upper bound and a proven lower bound; no exactness assumed.
"""
from pathlib import Path
from collections import Counter,defaultdict
from itertools import combinations
import json,hashlib,math,time,sys,copy
import numpy as np
import pandas as pd
import networkx as nx
from scipy.optimize import milp,Bounds,LinearConstraint,linear_sum_assignment
from scipy.sparse import coo_matrix

ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'analysis/graph_measurements_20261029';OUT.mkdir(exist_ok=True)
INPUT=ROOT/'analysis/manual_node_metrics_20261029';OLD=ROOT/'analysis/node_study_20261029'
MODELS={'MLClassificationRF','MLClassificationSVM','MLClassificationLR','MLClassificationCB'}
def graph(rid,nodes,edges):
    g=nx.DiGraph()
    for r in nodes[nodes.run==rid].itertuples():g.add_node(r.node_id,factory=r.factory,type=r.type)
    for r in edges[edges.run==rid].itertuples():
        if g.has_edge(r.source,r.target):g[r.source][r.target]['ports'].append((r.source_port,r.target_port))
        else:g.add_edge(r.source,r.target,ports=[(r.source_port,r.target_port)])
    assert nx.is_directed_acyclic_graph(g)
    for n in g:
        d=g.nodes[n];branch=tuple(sorted({g.nodes[a]['factory'] for a in nx.ancestors(g,n) if g.nodes[a]['type'] in MODELS}))
        # A uniquely identified classifier branch disambiguates repeated eval nodes.
        d['role']=(d['factory'],branch if len(branch)==1 else ())
    return g
def edge_list(g):return [(u,v,p) for u,v,d in g.edges(data=True) for p in d['ports']]
def edge_groups(g):return {(u,v):Counter(d['ports']) for u,v,d in g.edges(data=True)}
def label_count(g):return Counter(d['factory'] for _,d in g.nodes(data=True))
def jaccard(a,b):
    den=sum((a|b).values());return sum((a&b).values())/den if den else 1.
def edge_signature(g):
    return Counter((g.nodes[u]['role'],g.nodes[v]['role'],p) for u,v,p in edge_list(g))
def reach_signature(g):return Counter((g.nodes[u]['role'],g.nodes[v]['role']) for u in g for v in nx.descendants(g,u))
def equal(a,b):
    return nx.is_isomorphic(a,b,node_match=lambda x,y:x['factory']==y['factory'],edge_match=lambda x,y:Counter(x['ports'])==Counter(y['ports']))
def mapping_cost(a,b,mapping):
    ea=edge_groups(a);eb=edge_groups(b);base=len(a)+len(b)+len(edge_list(a))+len(edge_list(b))
    profit=sum(2-int(a.nodes[u]['factory']!=b.nodes[v]['factory']) for u,v in mapping.items())
    for (u,v),counts in ea.items():
        if u in mapping and v in mapping:
            other=eb.get((mapping[u],mapping[v]),Counter());profit+=min(sum(counts.values()),sum(other.values()))+sum((counts&other).values())
    return int(base-profit)
def heuristic(a,b):
    aa=list(a);bb=list(b)
    mat=np.array([[int(a.nodes[u]['factory']!=b.nodes[v]['factory'])+.035*abs(a.in_degree(u)-b.in_degree(v))+.035*abs(a.out_degree(u)-b.out_degree(v))+.15*int(a.nodes[u]['role'][1]!=b.nodes[v]['role'][1]) for v in bb] for u in aa])
    ii,jj=linear_sum_assignment(mat);m={aa[i]:bb[j] for i,j in zip(ii,jj)};cost=mapping_cost(a,b,m)
    for _ in range(6):
        best=cost;chosen=None;keys=list(m);unused_b=set(bb)-set(m.values());unused_a=set(aa)-set(m)
        for i,u in enumerate(keys):
            for v in keys[i+1:]:
                trial=m.copy();trial[u],trial[v]=trial[v],trial[u];c=mapping_cost(a,b,trial)
                if c<best:best=c;chosen=trial
            for v in unused_b:
                trial=m.copy();trial[u]=v;c=mapping_cost(a,b,trial)
                if c<best:best=c;chosen=trial
            for v in unused_a:
                trial=m.copy();trial[v]=trial.pop(u);c=mapping_cost(a,b,trial)
                if c<best:best=c;chosen=trial
        if chosen is None:break
        m=chosen;cost=best
    return cost,m
def ged(a,b,time_limit=20):
    start=time.perf_counter();aa=list(a);bb=list(b);ea=edge_list(a);eb=edge_list(b);na,nb,ma,mb=len(aa),len(bb),len(ea),len(eb);base=na+nb+ma+mb
    if na==0 or nb==0:return {'lower':base,'upper':base,'exact':True,'status':'empty graph edit path','seconds':time.perf_counter()-start,'mapping':{},'base':base}
    node_lb=max(na,nb)-sum((label_count(a)&label_count(b)).values())
    edge_lb=max(ma,mb)-sum((Counter(p for _,_,p in ea)&Counter(p for _,_,p in eb)).values())
    lb=node_lb+edge_lb;upper,mapping=heuristic(a,b)
    if equal(a,b):return {'lower':0,'upper':0,'exact':True,'status':'exact isomorphism','seconds':time.perf_counter()-start,'mapping':mapping,'base':base}
    if lb==upper:return {'lower':lb,'upper':upper,'exact':True,'status':'matching lower/upper bounds','seconds':time.perf_counter()-start,'mapping':mapping,'base':base}
    ia={n:i for i,n in enumerate(aa)};ib={n:i for i,n in enumerate(bb)};nxvars=na*nb;nvars=nxvars+ma*mb
    c=np.empty(nvars)
    for i,u in enumerate(aa):
        for j,v in enumerate(bb):c[i*nb+j]=-(2-int(a.nodes[u]['factory']!=b.nodes[v]['factory']))
    for i,(_,_,p) in enumerate(ea):
        for j,(_,_,q) in enumerate(eb):c[nxvars+i*mb+j]=-(2-int(p!=q))
    rr=[];cc=[];vv=[];lower=[];higher=[]
    def constraint(terms,lo,hi):
        r=len(lower)
        for k,v in terms:rr.append(r);cc.append(k);vv.append(v)
        lower.append(lo);higher.append(hi)
    for i in range(na):constraint([(i*nb+j,1) for j in range(nb)],1 if na<=nb else 0,1)
    for j in range(nb):constraint([(i*nb+j,1) for i in range(na)],1 if nb<=na else 0,1)
    for i in range(ma):constraint([(nxvars+i*mb+j,1) for j in range(mb)],0,1)
    for j in range(mb):constraint([(nxvars+i*mb+j,1) for i in range(ma)],0,1)
    oa=defaultdict(list);ina=defaultdict(list);ob=defaultdict(list);inb=defaultdict(list)
    for i,(u,v,p) in enumerate(ea):oa[u].append(i);ina[v].append(i)
    for j,(s,t,q) in enumerate(eb):ob[s].append(j);inb[t].append(j)
    # Aggregated endpoint implications tighten the LP relaxation without changing
    # the valid integer node mappings or the GED cost model.
    for i,(u,v,p) in enumerate(ea):
        for s,js in ob.items():constraint([(nxvars+i*mb+j,1) for j in js]+[(ia[u]*nb+ib[s],-1)],-np.inf,0)
        for t,js in inb.items():constraint([(nxvars+i*mb+j,1) for j in js]+[(ia[v]*nb+ib[t],-1)],-np.inf,0)
    for j,(s,t,q) in enumerate(eb):
        for u,ii in oa.items():constraint([(nxvars+i*mb+j,1) for i in ii]+[(ia[u]*nb+ib[s],-1)],-np.inf,0)
        for v,ii in ina.items():constraint([(nxvars+i*mb+j,1) for i in ii]+[(ia[v]*nb+ib[t],-1)],-np.inf,0)
    constraint([(k,float(v)) for k,v in enumerate(c)],-np.inf,upper-base+1e-8)
    A=coo_matrix((vv,(rr,cc)),shape=(len(lower),nvars)).tocsc()
    result=milp(c,integrality=np.r_[np.ones(nxvars),np.zeros(ma*mb)],bounds=Bounds(0,1),constraints=LinearConstraint(A,lower,higher),options={'time_limit':time_limit,'mip_rel_gap':0.0})
    # The edge variables are a bipartite matching LP once node matches are fixed.
    # Recover an integral, feasible edge assignment via exact per-pair counts.
    if result.x is not None:
        x=result.x[:nxvars].reshape(na,nb);assert np.max(np.abs(x-np.rint(x)))<1e-5
        mm={aa[i]:bb[j] for i,j in zip(*np.where(x>.5))};u=mapping_cost(a,b,mm)
        if u<upper:upper=u;mapping=mm
    dual=getattr(result,'mip_dual_bound',None)
    if dual is not None and np.isfinite(dual):lb=max(lb,int(math.ceil(base+dual-1e-6)))
    assert lb<=upper,(lb,upper,result.message)
    return {'lower':lb,'upper':upper,'exact':lb==upper,'status':str(result.message),'solver_status':int(result.status),'seconds':time.perf_counter()-start,'mapping':mapping,'base':base}
def main():
    nodes=pd.read_csv(INPUT/'node_inventory.csv');edges=pd.read_csv(OLD/'edge_inventory.csv');sources=pd.read_csv(INPUT/'source_manifest.csv')
    for r in sources.itertuples():assert hashlib.sha256((ROOT/r.path).read_bytes()).hexdigest()==r.sha256
    gs={rid:graph(rid,nodes,edges) for rid in nodes.run.unique()};rows=[];cache=[];maps=[]
    cache_file=OUT/'ged_cache.json'
    saved=json.loads(cache_file.read_text()) if cache_file.exists() else {}
    for family,gid,start in [('Survival','GT_1',10),('Classification','GT_2',20)]:
        gt=gs[gid]
        for task in range(start,start+10):
            rid=f'Auto_{task}';g=gs[rid]
            rep=next((r for r in cache if r['family']==family and equal(g,gs[r['run']])),None)
            if rep:
                result=rep['result'].copy();result['seconds']=0.;result['status']='reused after exact labelled/port isomorphism with '+rep['run'];result.pop('mapping',None)
            elif rid in saved and saved[rid].get('source_sha256')==sources.set_index('run').loc[rid,'sha256'] and saved[rid].get('reference_sha256')==sources.set_index('run').loc[gid,'sha256'] and (saved[rid]['result']['exact'] or saved[rid].get('solver_variant')=='aggregated_endpoint_v2'):
                result=saved[rid]['result'];result['mapping']={int(k):v for k,v in result.get('mapping',{}).items()}
            else:
                print('Solving full-graph GED:',rid,'vs',gid,flush=True);result=ged(gt,g,time_limit=20)
                saved[rid]={'source_sha256':sources.set_index('run').loc[rid,'sha256'],'reference_sha256':sources.set_index('run').loc[gid,'sha256'],'solver_variant':'aggregated_endpoint_v2','result':result};cache_file.write_text(json.dumps(saved,indent=2),encoding='utf-8')
            cache.append({'family':family,'run':rid,'result':result})
            if 'mapping' in result:
                for u,v in result['mapping'].items():maps.append(dict(run=rid,manual_node_id=u,auto_node_id=v,manual_factory=gt.nodes[u]['factory'],auto_factory=g.nodes[v]['factory'],same_factory=gt.nodes[u]['factory']==g.nodes[v]['factory']))
            nv,ng=len(g),len(gt);ev,eg=len(edge_list(g)),len(edge_list(gt));depth=nx.dag_longest_path_length(g);gtdepth=nx.dag_longest_path_length(gt)
            row=dict(run=rid,family=family,manual_reference=gid,nodes=nv,manual_nodes=ng,port_connections=ev,manual_port_connections=eg,node_multiset_jaccard=jaccard(label_count(gt),label_count(g)),directed_port_signature_jaccard=jaccard(edge_signature(gt),edge_signature(g)),reachability_signature_jaccard=jaccard(reach_signature(gt),reach_signature(g)),dag_longest_path_edges=depth,manual_longest_path_edges=gtdepth,depth_absolute_difference=abs(depth-gtdepth),weak_components=nx.number_weakly_connected_components(g),ged_lower=result['lower'],ged_upper=result['upper'],ged_exact=result['exact'],ged=result['upper'] if result['exact'] else np.nan,ged_normalization_base=result['base'],normalized_ged_lower=result['lower']/result['base'],normalized_ged_upper=result['upper']/result['base'],ged_solver_seconds=result['seconds'],ged_status=result['status'])
            rows.append(row);pd.DataFrame(rows).to_csv(OUT/'full_graph_metrics.csv',index=False,encoding='utf-8-sig');print(rid,'GED',f"[{result['lower']}, {result['upper']}]",'exact',result['exact'],flush=True)
    pd.DataFrame(maps).to_csv(OUT/'ged_node_mapping_representatives.csv',index=False,encoding='utf-8-sig')
    df=pd.DataFrame(rows);summary=[]
    for family,g in df.groupby('family'):
        for metric in ['node_multiset_jaccard','directed_port_signature_jaccard','reachability_signature_jaccard','depth_absolute_difference','nodes','port_connections']:
            vals=g[metric];summary.append(dict(family=family,metric=metric,n=len(vals),mean=vals.mean(),SE=vals.std(ddof=1)/np.sqrt(len(vals)),mean_lower_bound=np.nan,mean_upper_bound=np.nan,status='exact descriptive statistic'))
        for metric,lower_col,upper_col in [('labelled_GED','ged_lower','ged_upper'),('normalized_labelled_GED','normalized_ged_lower','normalized_ged_upper')]:
            lo=g[lower_col].mean();hi=g[upper_col].mean();exact=g.ged_exact.all()
            summary.append(dict(family=family,metric=metric,n=len(g),mean=lo if exact else np.nan,SE=g[upper_col].std(ddof=1)/np.sqrt(len(g)) if exact else np.nan,mean_lower_bound=lo,mean_upper_bound=hi,status='all exact' if exact else 'bounded; no SE for unknown exact GED'))
    pd.DataFrame(summary).to_csv(OUT/'graph_metric_summary.csv',index=False,encoding='utf-8-sig')
    pairwise=[]
    for family,start in [('Survival',10),('Classification',20)]:
        for a,b in combinations(range(start,start+10),2):pairwise.append(dict(family=family,run_a=f'Auto_{a}',run_b=f'Auto_{b}',full_labelled_port_graph_isomorphic=equal(gs[f'Auto_{a}'],gs[f'Auto_{b}'])))
    pd.DataFrame(pairwise).to_csv(OUT/'full_graph_generation_agreement.csv',index=False,encoding='utf-8-sig')
    print('Finished all 20 full-Manual graph comparisons.',flush=True)
if __name__=='__main__':sys.stdout.reconfigure(encoding='utf-8');main()
