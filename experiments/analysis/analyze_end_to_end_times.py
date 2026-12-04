"""Read the user's time workbook without modifying it; evaluate arithmetic only."""
from pathlib import Path
import ast,operator,json,hashlib,math,sys
import numpy as np
import pandas as pd
from openpyxl import load_workbook

ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'analysis/graph_measurements_20261029'
SOURCE=ROOT/'analysis/End_to_end_time_template.xlsx'
OPS={ast.Add:operator.add,ast.Sub:operator.sub,ast.Mult:operator.mul,ast.Div:operator.truediv}
def arithmetic_seconds(value):
    if isinstance(value,(int,float)) and not isinstance(value,bool):return float(value)
    if isinstance(value,str) and value.startswith('='):
        tree=ast.parse(value[1:],mode='eval')
        def calc(n):
            if isinstance(n,ast.Expression):return calc(n.body)
            if isinstance(n,ast.Constant) and isinstance(n.value,(int,float)) and not isinstance(n.value,bool):return float(n.value)
            if isinstance(n,ast.BinOp) and type(n.op) in OPS:return OPS[type(n.op)](calc(n.left),calc(n.right))
            if isinstance(n,ast.UnaryOp) and isinstance(n.op,(ast.UAdd,ast.USub)):return calc(n.operand)*(1 if isinstance(n.op,ast.UAdd) else -1)
            raise ValueError('Only numeric arithmetic formulas are accepted; no cell links, functions or executable content.')
        return float(calc(tree))
    raise ValueError('Expected seconds as a positive number or simple arithmetic formula.')
def main():
    before=hashlib.sha256(SOURCE.read_bytes()).hexdigest();wb=load_workbook(SOURCE,data_only=False);cached=load_workbook(SOURCE,data_only=True);rows=[]
    for title,family in [('生存时间','Survival'),('分类时间','Classification')]:
        ws=wb[title]
        for row in range(2,12):
            for platform,idcol,timecol,statuscol in [('NPP','B','C','F'),('Codex','D','E','G')]:
                cell=ws[f'{timecol}{row}'];raw=cell.value
                if raw is None:continue
                seconds=arithmetic_seconds(raw)
                if not np.isfinite(seconds) or seconds<=0:raise ValueError(f'{title}/{cell.coordinate}: invalid time')
                cache=cached[title][cell.coordinate].value;cache_matches=(math.isclose(float(cache),seconds,abs_tol=1e-8) if isinstance(cache,(int,float)) else None)
                rows.append(dict(family=family,platform=platform,run_id=ws[f'{idcol}{row}'].value,trial=ws[f'A{row}'].value,seconds=seconds,minutes=seconds/60,qualification_status=ws[f'{statuscol}{row}'].value,source_sheet=title,source_cell=cell.coordinate,raw_input=str(raw),excel_cached_value=cache,cache_matches_arithmetic=cache_matches))
    after=hashlib.sha256(SOURCE.read_bytes()).hexdigest();assert before==after,'Workbook changed during read; repeat analysis.'
    d=pd.DataFrame(rows);d.to_csv(OUT/'end_to_end_times.csv',index=False,encoding='utf-8-sig');summary=[]
    for (family,platform),g in d.groupby(['family','platform']):
        x=g.minutes.to_numpy();n=len(x);summary.append(dict(family=family,platform=platform,n=n,mean_minutes=x.mean(),SD_minutes=x.std(ddof=1) if n>1 else np.nan,SE_minutes=x.std(ddof=1)/np.sqrt(n) if n>1 else np.nan,median_minutes=np.median(x),q25_minutes=np.quantile(x,.25),q75_minutes=np.quantile(x,.75),min_minutes=x.min(),max_minutes=x.max(),mean_plus_minus_SE=f'{x.mean():.2f} ± {x.std(ddof=1)/np.sqrt(n):.2f}' if n>1 else f'{x.mean():.2f} (n=1)'))
    s=pd.DataFrame(summary);s.to_csv(OUT/'time_summary.csv',index=False,encoding='utf-8-sig');ratios=[]
    for family,g in s.groupby('family'):
        a=g.set_index('platform')
        if {'NPP','Codex'}.issubset(a.index):ratios.append(dict(family=family,NPP_mean_minutes=a.loc['NPP','mean_minutes'],Codex_mean_minutes=a.loc['Codex','mean_minutes'],NPP_over_Codex_mean_time_ratio=a.loc['NPP','mean_minutes']/a.loc['Codex','mean_minutes'],scope='descriptive ratio of group means; no assumed pairing or equal execution budgets'))
    pd.DataFrame(ratios).to_csv(OUT/'time_ratios.csv',index=False,encoding='utf-8-sig')
    (OUT/'time_input_provenance.json').write_text(json.dumps({'path':str(SOURCE.relative_to(ROOT)),'source_sha256':before,'records':len(d),'unit':'seconds entered by user; summarized in minutes','scope':'user-confirmed end-to-end duration','source_modified_by_analysis':False,'formula_handling':'strict arithmetic AST only; no formula functions, names, cell links or code execution','qualification':'not inferred from time; blank status remains unknown','pairing':'not inferred from matching task IDs','manual_time':'not supplied in the analyzed time sheets'},ensure_ascii=False,indent=2),encoding='utf-8')
    assert hashlib.sha256(SOURCE.read_bytes()).hexdigest()==before
    print(s[['family','platform','n','mean_plus_minus_SE','median_minutes']].to_string(index=False));print(pd.DataFrame(ratios).to_string(index=False))
if __name__=='__main__':sys.stdout.reconfigure(encoding='utf-8');main()
