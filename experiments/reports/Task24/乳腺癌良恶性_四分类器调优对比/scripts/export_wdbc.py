"""Draw WDBC (sklearn.datasets.load_breast_cancer) to CSV with 1=malignant.

Standalone pre-canvas data export. All modeling / tuning / evaluation afterwards
is done inside the NPP canvas by library nodes.
"""
import os
import json
import pandas as pd
from sklearn.datasets import load_breast_cancer

OUT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

d = load_breast_cancer(as_frame=True)
X = d.data.copy()
X.columns = [c.replace(' ', '_') for c in X.columns]
y = (d.target == 0).astype(int)          # sklearn raw: 0=malignant -> flip to 1=malignant
df = X.assign(malignant=y.values)
csv_path = os.path.join(OUT_DIR, 'data', 'wdbc.csv')
df.to_csv(csv_path, index=False, encoding='utf-8')

with open(os.path.join(OUT_DIR, 'data', 'feature_list.json'), 'w', encoding='utf-8') as f:
    json.dump(list(X.columns), f, ensure_ascii=False, indent=2)

print('CSV:', csv_path)
print('shape:', df.shape)
print('malignant counts:', df['malignant'].value_counts().to_dict())
print('columns:', list(X.columns))
