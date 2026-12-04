import os
for v in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[v]='1'
import pandas as pd
from sklearn.datasets import load_breast_cancer
d = load_breast_cancer(as_frame=True)
X = d.data.copy()
X.columns = [c.replace(' ','_') for c in X.columns]
y = (d.target == 0).astype(int)
df = X.assign(malignant=y.values)
base = 'C:/Users/RW/NPP/SessionHistory/2026-10-27_20_26_48_6c3694/多分类器基准与调优'
os.makedirs(base + '/data', exist_ok=True)
os.makedirs(base + '/results', exist_ok=True)
out = base + '/data/wdbc.csv'
df.to_csv(out, index=False, encoding='utf-8')
print('csv exists:', os.path.exists(out), os.path.getsize(out), 'bytes')
print('shape:', df.shape)
print('malignant(1):', int((y==1).sum()), 'benign(0):', int((y==0).sum()))
# cleanup the bogus escaped-path dir created by previous run
bad = base.rsplit('/',1)[0] + '/\\u591a\\u5206\\u7c7b\\u5668\\u57fa\\u51c6\\u4e0e\\u8c03\\u4f18'
print('bogus dir exists:', os.path.isdir(bad))
import shutil
if os.path.isdir(bad):
    shutil.rmtree(bad)
    print('removed bogus dir')
print(list(os.listdir(base)))