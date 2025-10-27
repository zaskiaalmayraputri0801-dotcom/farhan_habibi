import csv
from collections import Counter
import os
p = os.path.join(os.path.dirname(__file__), 'keypoint.csv')
ctr = Counter()
with open(p, newline='', encoding='utf-8') as f:
    reader = csv.DictReader(f)
    for r in reader:
        ctr[r['label']] += 1
print('Total rows (excluding header):', sum(ctr.values()))
print('\nLabel counts:')
for k, v in ctr.most_common():
    print(f'{k}: {v}')
