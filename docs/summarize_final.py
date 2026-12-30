"""実験 9 の表: runs/report/final_seed{0..4}/nested_summary.csv を seed 間でまとめる.

    python3 docs/summarize_final.py > runs/report/final_summary.log
"""

import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

RUNS = Path(__file__).resolve().parents[1] / 'runs' / 'report'
SEEDS = range(5)
VARIANTS = ['hx711@25', 'hx711@50', 'hx711@100', 'hx711@150', 'hx711@200', 'hx711@sel',
            'both@100', 'both@200', 'both@sel', 'both+frozen@sel', 'thr_level@0', 'thr_rise@0']

rows = defaultdict(list)
for s in SEEDS:
    for r in csv.DictReader(open(RUNS / f'final_seed{s}' / 'nested_summary.csv')):
        rows[(r['variant'], r['criterion'])].append(r)
for crit in ('fa0.2', 'fa0.5', 'fa1.0'):
    print(f'== {crit} (seed {SEEDS.start}-{SEEDS.stop - 1}: 平均 [最小-最大])')
    for v in VARIANTS:
        rs = rows[(v, crit)]
        if not rs:
            continue
        d = [int(r['detected']) for r in rs]
        fa = [float(r['fa_per_min']) for r in rs]
        slope = [float(r['fa_slope_per_min']) for r in rs]
        print(f'  {v:16s} 検出 {np.mean(d):5.1f}/{rs[0]["n_contact_bags"]} [{min(d)}-{max(d)}]'
              f'  誤検出 {np.mean(fa):.2f} [{min(fa):.2f}-{max(fa):.2f}]  坂 {np.mean(slope):.2f}')
for v in ('hx711@sel', 'both@sel'):
    eps = [c.split(':')[0] for r in rows[(v, 'fa0.5')] for c in r['chosen_thr_k'].split()]
    print(f'{v} 予算 0.5 で選ばれたエポック (5 seed x 5 fold):', {e: eps.count(e) for e in sorted(set(eps), key=int)})
