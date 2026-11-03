"""遅延と検出率の関係 (ロボットに依存しない検出器の性能) を描く.

    python3 docs/make_latency_figs.py [データセットのディレクトリ]

許す遅延 L (接触からの秒数、または接触から進んだ距離) ごとに、
「接触から L 以内に警報が出た割合」を、誤検出の予算ごとに求める。

- しきい値と k は L ごとに、入れ子の交差検証の内側の出力だけで選び直す
  (L が短いほど k が小さい方が有利になるため。外側の検証 fold のラベルは使わない)
- 人が停止ボタンを押した後は減速が入力に現れるので測れない。そのため各 L で、
  人が止める前に L が経過していた bag (L まで観測できた bag) だけを分母にする
- 誤検出の数え方は detection.py と同じ (L によらない)

実験 7 の出力 (runs/report/nested_seed{0,1,2}/) を使う。学習はしない。
"""

from __future__ import annotations

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from compare import load_npz  # noqa: E402
from dataset import load_dataset  # noqa: E402
from detection import DEFAULT_KS, DEFAULT_THRESHOLDS, alarm, bag_detection  # noqa: E402

RUNS = ROOT / 'runs' / 'report'
OUT = RUNS / 'latency'
FIGS = ROOT / 'docs' / 'figs'
DATASET = Path(sys.argv[1] if len(sys.argv) > 1 else '~/raspicat2/rosbags/chain/tsudanuma/tooi/dataset_circuit_v2').expanduser()
WARMUP, TOL = 10, 0.5
SEEDS = (0, 1, 2)
VARIANTS = ('hx711@200', 'both@100')
BUDGETS = (0.2, 0.5, 1.0)
COMBOS = [(float(t), k) for k in DEFAULT_KS for t in DEFAULT_THRESHOLDS]
L_TIME = np.round(np.arange(0.0, 1.51, 0.05), 2)      # [s]
L_DIST = np.arange(0.0, 30.1, 2.5)                     # [cm]
MIN_AT_RISK = 10                                        # これより少ない L は描かない (3 seed 平均の bag 数)


def speed_of(bag) -> float:
    """シナリオ名の末尾 (02 / 05) から走行速度 [m/s]."""
    return int(bag.scenario.rsplit('_', 1)[1]) / 10


class Table:
    """bag の集合と出力から、全 (θ, k) について bag ごとの遅延・観測できた時間と誤検出を求めておく."""

    def __init__(self, bags, preds: dict[str, np.ndarray]):
        contact = []
        fa = np.zeros(len(COMBOS))
        free = 0.0
        lat = []
        for b in bags:
            rows = [bag_detection(b, alarm(preds[b.rel], t, k, WARMUP), WARMUP, TOL, 'stop') for t, k in COMBOS]
            fa += [r['false_alarms'] for r in rows]
            free += rows[0]['free_time']
            r0 = rows[0]
            if 'onset' in r0 and not r0['excluded']:
                contact.append((b.rel, speed_of(b), r0['deadline'] - r0['onset']))
                lat.append([r['delay'] if r['detected'] else np.inf for r in rows])
        self.rels = [c[0] for c in contact]
        self.speed = np.array([c[1] for c in contact])
        self.avail = np.array([c[2] for c in contact])          # 接触から人の停止までの秒数
        self.lat = np.array(lat).T                               # [combo, bag] 接触からの遅延 [s] (未検出は inf)
        self.free_minutes = free / 60
        self.fa_rate = fa / self.free_minutes

    def detected(self, L: float, unit: str) -> tuple[np.ndarray, np.ndarray]:
        """→ (L 以内に検出したか [combo, bag], L まで観測できたか [bag])."""
        scale = self.speed * 100 if unit == 'cm' else np.ones_like(self.speed)
        return self.lat * scale <= L, self.avail * scale >= L


def choose(inner: Table, L: float, unit: str, budget: float) -> int:
    """内側だけで、誤検出 <= 予算 の中で L 以内の検出率が最大の (θ, k) を選ぶ (なければ誤検出最小)."""
    det, risk = inner.detected(L, unit)
    rate = (det & risk).sum(1) / max(risk.sum(), 1)
    ok = np.flatnonzero(inner.fa_rate <= budget)
    if len(ok) == 0:
        return int(np.argmin(inner.fa_rate))
    return int(ok[np.lexsort((inner.fa_rate[ok], -rate[ok]))[0]])


def run(bags) -> list[dict]:
    rows = []
    for variant in VARIANTS:
        for seed in SEEDS:
            src = RUNS / f'nested_seed{seed}'
            folds = json.loads((src / 'folds.json').read_text())
            oof = load_npz(src / 'oof' / f'{variant}.npz', bags)
            inner = {int(p.stem.removeprefix('fold')): load_npz(p, bags) for p in (src / 'inner' / variant).glob('fold*.npz')}
            n_folds = max(folds.values()) + 1
            outer_t, inner_t = {}, {}
            for f in range(n_folds):
                tr = [b for b in bags if folds[b.rel] != f]
                va = [b for b in bags if folds[b.rel] == f]
                inner_t[f] = Table(tr, inner[f])
                outer_t[f] = Table(va, oof)
            for unit, grid in (('s', L_TIME), ('cm', L_DIST)):
                for budget in BUDGETS:
                    for L in grid:
                        acc = defaultdict(int)
                        for f in range(n_folds):
                            c = choose(inner_t[f], L, unit, budget)
                            o = outer_t[f]
                            det, risk = o.detected(L, unit)
                            for sp in (0.2, 0.5, None):
                                m = risk if sp is None else risk & (o.speed == sp)
                                key = 'all' if sp is None else f'{sp}'
                                acc[f'n_{key}'] += int(m.sum())
                                acc[f'det_{key}'] += int((det[c] & m).sum())
                        rows.append({'variant': variant, 'seed': seed, 'unit': unit, 'budget': budget, 'L': float(L),
                                     **acc, 'fa_per_min': fold_fa(outer_t, inner_t, L, unit, budget)})
            print(f'{variant} seed {seed} done', flush=True)
    return rows


def fold_fa(outer_t, inner_t, L, unit, budget) -> float:
    """外側の全 fold を合わせた実際の誤検出率 (fold ごとに選んだ (θ, k) を当てたもの)."""
    n = t = 0.0
    for f, o in outer_t.items():
        c = choose(inner_t[f], L, unit, budget)
        n += o.fa_rate[c] * o.free_minutes  # 回数に戻して合算する
        t += o.free_minutes
    return n / t


def plot(rows: list[dict], path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.0))
    panels = ((axes[0], 's', '0.2', 'time after contact, 0.2 m/s runs'),
              (axes[1], 's', '0.5', 'time after contact, 0.5 m/s runs'),
              (axes[2], 'cm', 'all', 'distance after contact, both speeds'))
    for ax, unit, key, title in panels:
        for bi, budget in enumerate(BUDGETS):
            for variant, ls in zip(VARIANTS, ('-', '--')):
                sel = [r for r in rows if r['variant'] == variant and r['unit'] == unit and r['budget'] == budget]
                Ls = sorted({r['L'] for r in sel})
                xs, mean, lo, hi = [], [], [], []
                for L in Ls:
                    rs = [r for r in sel if r['L'] == L]
                    if np.mean([r[f'n_{key}'] for r in rs]) < MIN_AT_RISK:
                        continue
                    v = [r[f'det_{key}'] / r[f'n_{key}'] * 100 for r in rs]
                    xs.append(L), mean.append(np.mean(v)), lo.append(min(v)), hi.append(max(v))
                label = f'{variant}, FA <= {budget}/min'
                ax.plot(xs, mean, ls=ls, color=f'C{bi}', label=label, lw=1.4)
                if ls == '-':
                    ax.fill_between(xs, lo, hi, color=f'C{bi}', alpha=0.15)
        ax.set_title(title, fontsize=9)
        ax.set_xlabel('allowed delay [s]' if unit == 's' else 'allowed travel after contact [cm]')
        ax.set_ylim(0, 100)
        ax.grid(alpha=0.3)
        # 観測できた bag 数を上側の目盛りに
        sel = [r for r in rows if r['variant'] == VARIANTS[0] and r['unit'] == unit and r['budget'] == BUDGETS[0]
               and r['seed'] == SEEDS[0]]
        ns = {r['L']: r[f'n_{key}'] for r in sel if r[f'n_{key}'] >= MIN_AT_RISK}
        top = ax.secondary_xaxis('top')
        step = {'0.2': 0.25, '0.5': 0.05, 'all': 5.0}[key]
        ticks = [L for L in sorted(ns) if abs(L / step - round(L / step)) < 1e-6]
        top.set_xticks(ticks)
        top.set_xticklabels([str(ns[L]) for L in ticks], fontsize=6)
        top.set_xlabel('bags observable up to that delay (n)', fontsize=7)
    axes[0].set_ylabel('detected within the allowed delay [%]')
    axes[2].legend(fontsize=6, loc='lower right')
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def print_table(rows: list[dict]) -> None:
    for unit, key, Ls in (('s', '0.2', (0.2, 0.4, 0.6, 0.8, 1.0)), ('s', '0.5', (0.1, 0.2, 0.3, 0.4)),
                          ('cm', 'all', (5.0, 10.0, 15.0, 20.0))):
        print(f'\n== 許す遅延 [{unit}] ごとの検出率 [%] (速度 {key}, seed 0-2 平均 [最小-最大], n=観測できた bag 数 seed 0)')
        for variant in VARIANTS:
            for budget in BUDGETS:
                cells = []
                for L in Ls:
                    rs = [r for r in rows if r['variant'] == variant and r['unit'] == unit and r['budget'] == budget
                          and abs(r['L'] - L) < 1e-9]
                    v = [r[f'det_{key}'] / r[f'n_{key}'] * 100 for r in rs if r[f'n_{key}']]
                    cells.append(f'{L:g}: {np.mean(v):4.0f} [{min(v):3.0f}-{max(v):3.0f}] n={rs[0][f"n_{key}"]}')
                fa = np.mean([r['fa_per_min'] for r in rows if r['variant'] == variant and r['unit'] == unit
                              and r['budget'] == budget])
                print(f'  {variant:10s} 予算 {budget}: ' + ' | '.join(cells) + f'  (実際の誤検出 {fa:.2f})')


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    FIGS.mkdir(parents=True, exist_ok=True)
    bags = load_dataset(DATASET)
    rows = run(bags)
    with open(OUT / 'latency.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows(rows)
    print_table(rows)
    plot(rows, FIGS / 'latency.png')


if __name__ == '__main__':
    main()
