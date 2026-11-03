"""explainer.tex 用の図 (1 本の bag で入力・出力・警報を見る) を作る.

    python3 docs/make_explainer_figs.py [データセットのディレクトリ]

実験 7 の入れ子の評価 (seed 0, hx711@100, 予算 0.5 回/分) で、その bag の fold に選ばれたしきい値を使う。
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dataset import load_dataset  # noqa: E402
from detection import alarm, bag_detection, human_stop_time  # noqa: E402

RUNS = ROOT / 'runs' / 'report'
FIGS = ROOT / 'docs' / 'figs'
DATASET = Path(sys.argv[1] if len(sys.argv) > 1 else '~/raspicat2/rosbags/chain/tsudanuma/tooi/dataset_circuit_v2').expanduser()
VARIANT = 'hx711@100'


def chosen(fold: int) -> tuple[float, int]:
    rows = csv.DictReader(open(RUNS / 'nested_seed0_v3' / 'nested_summary.csv'))
    r = next(r for r in rows if r['variant'] == VARIANT and r['criterion'] == 'fa0.5')
    thr, k = r['chosen_thr_k'].split()[fold].split('/')
    return float(thr), int(k)


def main() -> None:
    bags = load_dataset(DATASET)
    folds = json.loads((RUNS / 'nested_seed0' / 'folds.json').read_text())
    oof = np.load(RUNS / 'nested_seed0' / 'oof' / f'{VARIANT}.npz')
    picks = []
    for want in ('step_100_down_choku_02', 'step_20_down_choku_02', 'sakamichi_up'):
        for b in bags:
            if want not in b.scenario:
                continue
            thr, k = chosen(folds[b.rel])
            p = oof[b.rel.replace('/', '__')]
            r = bag_detection(b, alarm(p, thr, k, 10), 10, 0.5)
            ok = (r.get('detected') if 'onset' in r else r['false_alarms'] > 0)
            if ok == (want != 'step_20_down_choku_02'):
                picks.append((want, b, p, thr, k, r))
                break
    titles = {'step_100_down_choku_02': '(a) 100 mm down, 0.2 m/s: detected in time',
              'step_20_down_choku_02': '(b) 20 mm down, 0.2 m/s: missed',
              'sakamichi_up': '(c) slope up (no step): false alarm'}
    fig, axes = plt.subplots(2, len(picks), figsize=(12, 4.6), sharex='col')
    for j, (want, b, p, thr, k, r) in enumerate(picks):
        t = b.elapsed
        a = alarm(p, thr, k, 10)
        ax0, ax1 = axes[0, j], axes[1, j]
        ax0.plot(t, (b.raw - np.median(b.raw[:10])) / 1000, lw=0.8, color='C0')
        ax0.set_title(titles[want], fontsize=9)
        ax1.plot(t, p, lw=0.9, color='C3', label='contact probability (GRU output)')
        ax1.axhline(thr, color='gray', ls='--', lw=0.8, label=f'threshold {thr:.2f} (k={k})')
        ax1.fill_between(t, 0, 1, where=a, color='C1', alpha=0.25, step='post', label='alarm (= stop)')
        for ax in (ax0, ax1):
            on = np.flatnonzero(b.label >= 1)
            if len(on):
                ax.axvspan(t[on[0]], t[on[-1]], color='green', alpha=0.08)
                ax.axvline(t[on[0]], color='green', lw=1)
            st = human_stop_time(b)
            for s in ([st] if st is not None else b.stop_presses):
                ax.axvline(s, color='k', ls=':', lw=1)
        ax1.set_ylim(-0.03, 1.03)
        ax1.set_xlabel('time [s]')
        ax0.grid(alpha=0.3)
        ax1.grid(alpha=0.3)
        print(want, b.rel, r)
    axes[0, 0].set_ylabel('hx711 - baseline [x1000]')
    axes[1, 0].set_ylabel('contact probability')
    axes[1, 0].legend(fontsize=6, loc='upper left')
    fig.text(0.5, 0.005, 'green line/area: contact label (from video),  dotted: human stop button', ha='center',
             fontsize=8)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(FIGS / 'example_bags.png', dpi=150)


if __name__ == '__main__':
    main()
