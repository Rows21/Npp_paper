"""Read-only source audit. Never executes saved scripts or unpickles saved models."""
from pathlib import Path
import os, re, json, io, tarfile, hashlib, sys
import xml.etree.ElementTree as ET
import lz4.frame
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'analysis'
NS = {'c':'http://www.decisionlinnc.org/2008/09/XMLConfig'}
SKIP = {'.venv','venv','__pycache__','.git','.pytest_cache','.uv-cache','uv-cache','site-packages','node_modules','cache','.cache','.python','.tmp','.mplconfig'}
def files(root):
    for d, dirs, names in os.walk(root):
        dirs[:] = [x for x in dirs if x not in SKIP and not x.startswith(('.venv','.uv'))]
        for name in names:
            yield Path(d)/name
def entries(el):
    return {x.get('key'):x.get('value') for x in el.findall('c:entry',NS)} if el is not None else {}
def config(el,key): return el.find(f"c:config[@key='{key}']",NS)
def decode(s): return re.sub(r'%%(\d{5})',lambda m:chr(int(m[1])),s or '')
def sloc(s):
    return sum(bool(x.strip()) and not x.lstrip().startswith(('#','```')) for x in s.splitlines())
def savecsv(rows,name): pd.DataFrame(rows).to_csv(OUT/name,index=False,encoding='utf-8-sig')
def audit():
    import pyarrow.ipc as ipc
    allnodes=[]; edges=[]; runs=[]; artifacts=[]; tables=[]; codes=[]; manifestrows=[]
    for arm,base,ids in [('NPP','reports',range(10,30)),('Codex','Codex',range(10,30)),('NPPManual','Task1_NPPManual',[1]),('NPPManual','Task2_NPPManual',[2]),('ManualCode','TASK1GT',[1]),('ManualCode','TASK2GT',[2])]:
      for t in ids:
        root=ROOT/base/(f'Task{t}' if arm in ['NPP','Codex'] else '')
        ff=list(files(root)); family='Survival' if (t<20 if arm in ['NPP','Codex'] else t==1) else 'Classification'
        rid=f'{arm}_{t}'
        for p in ff:
            artifacts.append(dict(run=rid,arm=arm,task=t,family=family,path=str(p.relative_to(ROOT)),ext=p.suffix.lower(),bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
        rr=dict(run=rid,arm=arm,task=t,family=family,n_files=len(ff),external_script_sloc=0)
        for p in ff:
            if p.suffix.lower() in ['.py','.r','.rmd']:
                text=p.read_text(encoding='utf-8-sig',errors='replace'); n=sloc(text)
                rr['external_script_sloc']+=n
                codes.append(dict(run=rid,location=str(p.relative_to(ROOT)),sloc=n,kind='external',sha256=hashlib.sha256(text.encode()).hexdigest()))
        pp=[p for p in ff if p.suffix=='.npp']
        rr['workflow_archive']=bool(pp); rr['human_report']=any(p.suffix.lower() in ['.html','.docx','.pdf'] and 'plot' not in p.stem.lower() and 'diagnostic' not in p.stem.lower() for p in ff)
        rr['embedded_script_sloc']=0
        if pp:
            p=pp[0]; z=tarfile.open(fileobj=io.BytesIO(lz4.frame.decompress(p.read_bytes())))
            members={m.name:m for m in z.getmembers() if m.isfile()}
            wr=ET.fromstring(z.extractfile('workflow.decisionlinnc').read())
            rr['workflow_state']=entries(wr).get('state');rr['created_by_version']=entries(wr).get('created_by')
            nodeconfig=config(wr,'nodes'); local=[]
            for nd in nodeconfig:
                ne=entries(nd); sn=ne['node_settings_file']; r=ET.fromstring(z.extractfile(sn).read());e=entries(r)
                model=config(r,'model'); me=entries(model); annot=entries(config(r,'nodeAnnotation')).get('text','')
                fac=e.get('factory',''); short=fac.split(',')[0].split('.')[-1].removesuffix('NodeFactory')
                code=decode(me.get('Code',''));code_n=sloc(code)
                script=short in ['RScript','PythonScript','Script']
                nr=dict(run=rid,arm=arm,task=t,family=family,node_id=int(ne['id']),node_type=short,factory=fac,state=e.get('state'),version=e.get('node-bundle-version'),is_script=script,script_sloc=code_n,annotation=decode(annot),parameter_entries=len(model.findall('.//c:entry',NS)) if model is not None else 0,settings_member=sn)
                rr['embedded_script_sloc']+=code_n
                local.append(nr);allnodes.append(nr)
                dest=OUT/'evidence'/rid/f"node_{ne['id']}_{short}"
                dest.parent.mkdir(parents=True,exist_ok=True)
                dest.with_suffix('.json').write_text(json.dumps({'metadata':nr,'model_entries':{x.get('key'):decode(x.get('value')) for x in model.findall('.//c:entry',NS)} if model is not None else {}},ensure_ascii=False,indent=2),encoding='utf-8')
                if code:
                    dest.with_suffix('.py' if short=='PythonScript' else '.R').write_text(code,encoding='utf-8')
                    codes.append(dict(run=rid,location=sn,sloc=code_n,kind='embedded',sha256=hashlib.sha256(code.encode()).hexdigest()))
            conn=config(wr,'connections');ee=[]
            for ce in (conn if conn is not None else []):
                e=entries(ce);er=dict(run=rid,source=int(e['sourceID']),target=int(e['destID']),source_port=int(e['sourcePort']),target_port=int(e['destPort']));edges.append(er);ee.append(er)
            nodeset={n['node_id'] for n in local}; deps={x:set() for x in nodeset}
            for e in ee:deps[e['target']].add(e['source'])
            depth={};active=set()
            def dep(x):
                if x in active:raise ValueError('Cycle')
                if x not in depth:
                    active.add(x);depth[x]=1+max((dep(y) for y in deps[x]),default=0);active.remove(x)
                return depth[x]
            for x in nodeset:dep(x)
            rr.update(nodes=len(local),edges=len(ee),dag_depth=max(depth.values()),max_level_width=max(list(depth.values()).count(k) for k in set(depth.values())),script_nodes=sum(n['is_script'] for n in local),executed_nodes=sum(n['state']=='EXECUTED' for n in local),annotated_nodes=sum(bool(n['annotation'].strip()) for n in local))
            rr['builtin_share']=1-rr['script_nodes']/rr['nodes']
            for name,m in members.items():
                if name.endswith(('.dlable','/data.zip')):
                    b=z.extractfile(m).read()
                    if b.startswith(b'ARROW1'):
                        df=ipc.open_file(io.BytesIO(b)).read_all().to_pandas()
                        dest=OUT/'embedded_tables'/rid/re.sub(r'[^\w.-]','_',name).removesuffix('.zip')
                        dest=Path(str(dest)+'.csv');dest.parent.mkdir(parents=True,exist_ok=True);df.to_csv(dest,index=False,encoding='utf-8-sig')
                        tables.append(dict(run=rid,member=name,rows=len(df),columns=len(df.columns),export=str(dest.relative_to(ROOT))))
            for name in ['workflow.svg','workflow.decisionlinnc']:
                if name in members:
                    dest=OUT/'evidence'/rid/name;dest.write_bytes(z.extractfile(name).read())
        for p in ff:
            if p.name=='workflow_result_manifest.json':
                m=json.loads(p.read_text(encoding='utf-8-sig'))
                manifestrows.append(dict(run=rid,reported_total_files=m.get('TotalFiles'),listed_files=sum(len(n.get('Files',[])) for n in m['Nodes']),nodes=m.get('TotalNodes'),failed_entries=len(m.get('Failed',[])),collected_at=m.get('CollectedAt')))
        runs.append(rr)
    for name,rows in [('run_audit.csv',runs),('node_audit.csv',allnodes),('edge_audit.csv',edges),('artifact_inventory.csv',artifacts),('embedded_table_index.csv',tables),('code_inventory.csv',codes),('manifest_audit.csv',manifestrows)]:savecsv(rows,name)
    print(pd.DataFrame(runs).to_string(index=False))
if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8');audit()
