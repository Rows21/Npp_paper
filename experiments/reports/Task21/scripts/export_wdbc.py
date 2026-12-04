import sys, os
for v in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[v]='1'
import sklearn, pandas as pd
from sklearn.datasets import load_breast_cancer
d = load_breast_cancer(as_frame=True)
X = d.data.copy()
X.columns = [c.replace(' ','_') for c in X.columns]
y = (d.target == 0).astype(int)   # sklearn: 0=malignant -> flip so 1=malignant
df = X.assign(malignant=y.values)
base = r'C:/Users/RW/NPP/SessionHistory/2026-10-27_20_26_48_6c3694/\u591a\u5206\u7c7b\u5668\u57fa\u51c6\u4e0e\u8c03\u4f18'
os.makedirs(base + '/data', exist_ok=True)
os.makedirs(base + '/results', exist_ok=True)
out = base + '/data/wdbc.csv'
df.to_csv(out, index=False, encoding='utf-8')
print('interpreter:', sys.executable)
print('sklearn:', sklearn.__version__)
print('shape:', df.shape)
print('malignant(1):', int((y==1).sum()), 'benign(0):', int((y==0).sum()))
print('columns:', ','.join(df.columns.tolist()))
print('csv:', out, os.path.getsize(out), 'bytes')