"""report.tex の図と表の数字を runs/report/ の実験結果から作る.

    python3 docs/make_figs.py [データセットのディレクトリ]

図は docs/figs/ に、表の数字は標準出力に出す。
"""

from __future__ import annotations

import csv
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dataset import load_dataset  # noqa: E402
from detection import alarm, bag_detection, evaluate_detection, sweep  # noqa: E402
from estimator import raw_features  # noqa: E402

RUNS = ROOT / 'runs' / 'report'
FIGS = ROOT / 'docs' / 'figs'
DATASET = Path(sys.argv[1] if len(sys.argv) > 1 else '~/raspicat2/rosbags/chain/tsudanuma/tooi/dataset_circuit_v2').expanduser()
BUDGETS = ['0.2', '0.5', '1.0']
plt.rcParams.update({'font.size': 9})


def read_summary(d: Path) -> dict[tuple[str, str], dict]:
    return {(r['variant'], r['budget']): r for r in csv.DictReader(open(d / 'summary.csv'))}


def seed_table(dirs: list[Path], variants: list[str], title: str, path: Path) -> None:
    """設定 × 予算ごとに、seed ごとの検出数を点で、平均を横棒で描く。表の数字も出す."""
    sums = [read_summary(d) for d in dirs]
    fig, axes = plt.subplots(1, len(BUDGETS), figsize=(10, 3), sharey=True)
    print(f'\n== {title} (検出数 / 91, seed ごと)')
    for ax, b in zip(axes, BUDGETS):
        for i, v in enumerate(variants):
            dets = [int(s[(v, b)]['detected']) for s in sums if (v, b) in s]
            ax.scatter([i] * len(dets), np.array(dets) / 91 * 100, color=f'C{i // 2}', s=14, alpha=0.7)
            if dets:
                ax.hlines(np.mean(dets) / 91 * 100, i - 0.3, i + 0.3, color='k', lw=1.5)
            print(f'  budget {b} {v:20s} mean={np.mean(dets) if dets else float("nan"):5.1f}  {dets}')
        ax.set_xticks(range(len(variants)))
        ax.set_xticklabels(variants, rotation=45, ha='right', fontsize=7)
        ax.set_title(f'false alarms <= {b} /min')
        ax.grid(axis='y', alpha=0.3)
    axes[0].set_ylabel('detection rate in time [%]')
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def scenario_fa(dirs: list[Path], variants: list[str]) -> None:
    """誤検出≤0.5/min の動作点で、坂・平地・段差の接触前の誤検出率と 20mm 下りの検出数."""
    print('\n== 誤検出≤0.5/min の動作点: 区間別の誤検出率 [/min] と 20mm 下りの検出数 (seed 合計)')
    for v in variants:
        fa, mins, d20 = defaultdict(int), defaultdict(float), []
        for d in dirs:
            n20 = 0
            for r in csv.DictReader(open(d / 'by_scenario.csv')):
                if r['variant'] != v or r['budget'] != '0.5':
                    continue
                g = 'slope' if 'sakamichi' in r['scenario'] else 'flat' if 'seijo' in r['scenario'] else 'step'
                fa[g] += int(r['false_alarms'])
                mins[g] += float(r['free_minutes'])
                if 'step_20_down' in r['scenario']:
                    n20 += int(r['detected'])
            d20.append(n20)
        print(f'  {v:14s} ' + '  '.join(f'{g} {fa[g] / mins[g]:.2f}' for g in ('slope', 'flat', 'step'))
              + f'  20mm下り {d20}/10')


def deadline_fig(bags) -> None:
    """接触から 停止ボタン / cmd_vel の減速開始 / odom 停止 までの時間の分布."""
    press, dec, odom_stop = [], [], []
    for b in bags:
        i = b.onset_index()
        if i is None:
            continue
        t0 = b.elapsed[i]
        p = b.stop_presses[b.stop_presses >= t0 - 1.0]
        if len(p):
            press.append(p[0] - t0)
        cv = b.extra['/cmd_vel|linear.x']
        vmax = np.abs(cv[:i]).max()
        k = np.flatnonzero((np.arange(len(b)) > i) & (np.abs(cv) < 0.95 * vmax))
        if len(k):
            dec.append(b.elapsed[k[0]] - t0)
        odom_stop.append(b.elapsed[np.flatnonzero(b.label == 1)[-1]] - t0)
    fig, ax = plt.subplots(figsize=(6, 2.6))
    bins = np.arange(-0.5, 3.01, 0.1)
    for x, lab in ((press, 'stop button pressed'), (dec, 'cmd_vel starts to drop'), (odom_stop, 'odom stopped (old deadline)')):
        ax.hist(x, bins=bins, histtype='step', lw=1.5, label=f'{lab} (median {np.median(x):.2f}s)')
    ax.set_xlabel('time after contact onset [s]')
    ax.set_ylabel('bags')
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(FIGS / 'deadline.png', dpi=150)
    plt.close(fig)
    print(f'\n== 接触からの時間 中央値: ボタン {np.median(press):.2f}s, 減速開始 {np.median(dec):.2f}s, '
          f'odom 停止 {np.median(odom_stop):.2f}s')


def start_fp_fig(bags) -> None:
    """走り出しで hx711 が跳ねる例 (odom の速度と並べる)."""
    b = next(b for b in bags if b.rel.endswith('rosbag2_2026_10_22-19_03_20'))
    fig, ax = plt.subplots(figsize=(7, 2.6))
    ax.plot(b.elapsed, raw_features(b.raw, 10)[:, 0], color='k', lw=1, label='hx711 raw - baseline')
    for lab, color in ((1, '#f4a261'), (2, '#e76f51')):
        ax.fill_between(b.elapsed, 0, 1, where=b.label == lab, color=color, alpha=0.3,
                        transform=ax.get_xaxis_transform(), step='post', lw=0, label=f'label {lab}')
    ax2 = ax.twinx()
    ax2.plot(b.elapsed, b.extra['/odom|twist.twist.linear.x'], color='tab:blue', lw=1, label='odom v [m/s]')
    ax2.set_ylabel('odom v [m/s]', color='tab:blue')
    ax.set_xlabel('elapsed [s]')
    ax.set_title(b.rel, fontsize=8)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=7, loc='lower left')
    fig.tight_layout()
    fig.savefig(FIGS / 'start_fp.png', dpi=150)
    plt.close(fig)


def step20_fig(bags, oof_path: Path) -> None:
    """段差ごとに hx711 と接触確率を接触時刻で揃えて重ねる。表の数字 (変化量・ノイズ) も出す."""
    oof = np.load(oof_path)
    keys = [(20, 'down'), (50, 'down'), (100, 'down'), (20, 'up')]
    fig, axes = plt.subplots(2, len(keys), figsize=(12, 4.8), sharex=True)
    stats = defaultdict(list)
    for b in bags:
        if b.step_height is None:
            continue
        i = b.onset_index()
        t = b.elapsed - b.elapsed[i]
        lv = raw_features(b.raw, 10)[:, 0]
        l1 = np.flatnonzero(b.label == 1)
        pre, post = lv[max(0, i - 10):i], lv[i:l1[-1] + 1]
        speed = b.scenario.rsplit('_', 1)[1]
        stats[(b.step_height, b.direction, speed)].append((np.abs(post - pre.mean()).max(), pre.std()))
        if (b.step_height, b.direction) in keys:
            c = keys.index((b.step_height, b.direction))
            color = 'C0' if speed == '02' else 'C3'
            axes[0, c].plot(t, lv, color=color, lw=0.8, alpha=0.7)
            axes[1, c].plot(t, oof[b.rel.replace('/', '__')], color=color, lw=0.8, alpha=0.7)
    for c, (h, d) in enumerate(keys):
        axes[0, c].set_title(f'{h} mm {d} (blue 0.2 m/s, red 0.5 m/s)', fontsize=8)
        for ax in axes[:, c]:
            ax.axvline(0, color='k', lw=0.8)
            ax.axvline(0.97, color='gray', lw=0.8, ls='--')
        axes[1, c].set_ylim(0, 1)
        axes[1, c].set_xlabel('t - contact onset [s]')
    axes[0, 0].set_xlim(-3, 3)
    axes[0, 0].set_ylabel('hx711 raw - baseline')
    axes[1, 0].set_ylabel('p_contact (hx711 only)')
    fig.tight_layout()
    fig.savefig(FIGS / 'step20.png', dpi=150)
    plt.close(fig)
    print('\n== 接触後の変化量 / 接触前の走行ノイズ (中央値)')
    for k in sorted(stats, key=lambda k: (k[1], k[0], k[2])):
        a = np.array(stats[k])
        print(f'  {k[0]:>3} {k[1]:4s} {k[2]}: 変化量 {np.median(a[:, 0]):7.0f}  ノイズ {np.median(a[:, 1]):6.0f}'
              f'  S/N {np.median(a[:, 0] / a[:, 1]):5.1f}')


def leak_check(bags, oof_dir: Path) -> None:
    """odom 停止を締め切りにしたとき、20mm 下りで速度入力ありのモデルが人の停止と同時に検出していたか."""
    print('\n== 20mm 下り 0.2 m/s: 検出時刻 - 停止ボタン時刻 [s] (旧締め切り, thr=0.5 k=3)')
    for v in ('hx711@100', 'cmd_vel@100'):
        oof = np.load(oof_dir / 'oof' / f'{v}.npz')
        diffs = []
        for b in bags:
            if b.scenario.endswith('step_20_down_choku_02'):
                a = alarm(oof[b.rel.replace('/', '__')], 0.5, 3, 10)
                i = b.onset_index()
                deadline = np.flatnonzero(b.label == 1)[-1]
                hits = np.flatnonzero(a[i:deadline + 1])
                p = b.stop_presses[b.stop_presses >= b.elapsed[i] - 1][0]
                diffs.append(round(b.elapsed[i + hits[0]] - p, 2) if len(hits) else None)
        print(f'  {v:12s} {diffs}')


def area_of(scenario: str) -> str:
    return 'slope' if 'sakamichi' in scenario else 'flat' if 'seijo' in scenario else 'step'


def seed_pairs(dirs: list[Path]) -> None:
    """同じ seed (= 同じ分割) どうしで contact_onset と three_class の検出数を比べる."""
    print('\n== seed ごとの対比較: contact_onset - three_class (検出数の差, 正なら onset の勝ち)')
    sums = [read_summary(d) for d in dirs]
    for e in (100, 200):
        for b in BUDGETS:
            diffs = []
            for s in sums:
                a, c = s.get((f'contact_onset@{e}', b)), s.get((f'three_class@{e}', b))
                diffs.append(int(a['detected']) - int(c['detected']) if a and c else None)
            print(f'  @{e} 誤検出<={b}: {diffs}')


def matched_fa(bags, oof_dirs: list[Path], variants: list[str], targets=(0.65, 0.75)) -> dict:
    """検出率を揃えた点 (検出率 >= target の中で誤検出率が最小) での区間別の誤検出率 [回/分]."""
    out = {}
    print('\n== 検出率を揃えた点での区間別の誤検出率 [回/分] (seed ごと → 平均)')
    for target in targets:
        print(f'  検出率 >= {target:.0%}')
        for v in variants:
            per_seed = []
            for d in oof_dirs:
                npz = np.load(d / 'oof' / f'{v}.npz')
                oof = {b.rel: npz[b.rel.replace('/', '__')] for b in bags}
                pts = [p for p in sweep(bags, oof, 10, 0.5) if p['detection_rate'] >= target]
                if not pts:
                    continue
                op = min(pts, key=lambda p: (p['fa_per_min'], -p['detection_rate']))
                _, rows = evaluate_detection(bags, oof, op['thr'], op['k'], 10, 0.5)
                fa, mins = defaultdict(int), defaultdict(float)
                for r in rows:
                    fa[area_of(r['scenario'])] += r['false_alarms']
                    mins[area_of(r['scenario'])] += r['free_time'] / 60
                per_seed.append({g: fa[g] / mins[g] for g in ('slope', 'flat', 'step')})
            mean = {g: float(np.mean([x[g] for x in per_seed])) for g in ('slope', 'flat', 'step')}
            out[(target, v)] = (mean, per_seed)
            print(f'    {v:12s} ' + '  '.join(
                f'{g} {mean[g]:.2f} {[round(x[g], 2) for x in per_seed]}' for g in ('slope', 'flat', 'step')))
    return out


def matched_fa_fig(res: dict, variants: list[str], path: Path) -> None:
    targets = sorted({t for t, _ in res})
    areas = ('slope', 'flat', 'step')
    fig, axes = plt.subplots(1, len(targets), figsize=(10, 3), sharey=True)
    w = 0.8 / len(variants)
    for ax, target in zip(axes, targets):
        for i, v in enumerate(variants):
            mean, per_seed = res[(target, v)]
            x = np.arange(len(areas)) + (i - (len(variants) - 1) / 2) * w
            ax.bar(x, [mean[g] for g in areas], w, color=f'C{i}', label=v)
            for j, g in enumerate(areas):
                ax.scatter([x[j]] * len(per_seed), [p[g] for p in per_seed], color='k', s=5, zorder=3)
        ax.set_xticks(range(len(areas)))
        ax.set_xticklabels(['slope', 'flat road', 'step (before contact)'])
        ax.set_title(f'detection rate >= {target:.0%}')
        ax.grid(axis='y', alpha=0.3)
    axes[0].set_ylabel('false alarms [/min]')
    axes[-1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def step_detection(dirs: list[Path], variants: list[str], budget: str, path: Path | None = None) -> None:
    """誤検出の予算を揃えたときの、段差の種類ごとの検出数 (3 seed 合計) と hx711 との差."""
    det = defaultdict(lambda: defaultdict(int))
    n = defaultdict(lambda: defaultdict(int))
    for d in dirs:
        for r in csv.DictReader(open(d / 'by_scenario.csv')):
            if r['budget'] != budget or r['variant'] not in variants or not r['contact_bags']:
                continue
            key = r['scenario'].split('/')[1].replace('step_', '').replace('_choku', '')
            det[r['variant']][key] += int(r['detected'])
            n[r['variant']][key] += int(r['contact_bags'])
    keys = sorted(det[variants[0]], key=lambda k: (k.split('_')[1], int(k.split('_')[0]), k.split('_')[2]))
    base = variants[0]
    print(f'\n== 誤検出<={budget}/min での段差ごとの検出数 (3 seed 合計 / 本数)  差は {base} との比較')
    print('  ' + f'{"":14s}' + ''.join(f'{v:>16s}' for v in variants))
    for k in keys:
        cells = [f'{det[base][k]:>3}/{n[base][k]:<3}']
        for v in variants[1:]:
            dd = det[v][k] - det[base][k]
            cells.append(f'{det[v][k]:>3}/{n[v][k]:<3}({dd:+d})')
        print(f'  {k:14s}' + ''.join(f'{c:>16s}' for c in cells))
    tot = {v: sum(det[v].values()) for v in variants}
    print('  合計          ' + ''.join(f'{tot[v]:>16d}' for v in variants))
    if path is None:
        return
    fig, ax = plt.subplots(figsize=(10, 3.2))
    w = 0.8 / len(variants)
    for i, v in enumerate(variants):
        x = np.arange(len(keys)) + (i - (len(variants) - 1) / 2) * w
        ax.bar(x, [det[v][k] / n[v][k] * 100 for k in keys], w, color=f'C{i}', label=v)
    ax.set_xticks(range(len(keys)))
    ax.set_xticklabels([k.replace('_', ' ') for k in keys], rotation=45, ha='right', fontsize=7)
    ax.set_ylabel('detection rate in time [%]')
    ax.set_title(f'false alarms <= {budget} /min (3 seeds pooled)')
    ax.grid(axis='y', alpha=0.3)
    ax.legend(fontsize=7, ncol=len(variants))
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# --- 入れ子の評価・凍結テスト (実験 7) ----------------------------------------

NESTED_VARIANTS = ['hx711@100', 'hx711@200', 'cmd_vel@100', 'cmd_vel@200', 'odom@100', 'odom@200',
                   'both@100', 'both@200', 'three_class@100', 'three_class@200']


def read_nested(d: Path) -> dict[tuple[str, str], dict]:
    return {(r['variant'], r['criterion']): r for r in csv.DictReader(open(d / 'nested_summary.csv'))}


def nested_table(dirs: list[Path]) -> None:
    """入れ子の評価 (しきい値は内側だけで選ぶ) の検出数と、外側で実際に出た誤検出率."""
    ns = [read_nested(d) for d in dirs]
    for crit in ('fa0.5', 'fa1.0', 'det0.65', 'det0.75'):
        print(f'\n== 入れ子の評価 基準 {crit}: 検出数/88, 誤検出率 [回/分] (全体, 坂, 平地, 段差前), seed ごと → 平均')
        for v in NESTED_VARIANTS:
            rs = [n[(v, crit)] for n in ns]
            det = [int(r['detected']) for r in rs]
            fa = {k: [float(r[k]) for r in rs] for k in ('fa_per_min', 'fa_slope_per_min', 'fa_flat_per_min',
                                                       'fa_step_per_min')}
            print(f'  {v:16s} 検出 {np.mean(det):5.1f} {det}  誤検出 {np.mean(fa["fa_per_min"]):.2f} '
                  f'{[round(x, 2) for x in fa["fa_per_min"]]}  坂 {np.mean(fa["fa_slope_per_min"]):.2f} '
                  f'平地 {np.mean(fa["fa_flat_per_min"]):.2f} 段差前 {np.mean(fa["fa_step_per_min"]):.2f}')


def nested_fig(dirs: list[Path], path: Path) -> None:
    """入れ子の評価で、外側で実際に出た誤検出率と検出率 (seed ごとの点と平均)."""
    ns = [read_nested(d) for d in dirs]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for ax, crit, title in ((axes[0], 'fa0.5', 'thresholds chosen for <= 0.5 FA/min (inner CV)'),
                            (axes[1], 'fa1.0', 'thresholds chosen for <= 1.0 FA/min (inner CV)')):
        for i, v in enumerate(NESTED_VARIANTS):
            rs = [n[(v, crit)] for n in ns]
            x = [float(r['fa_per_min']) for r in rs]
            y = [int(r['detected']) / int(r['n_contact_bags']) * 100 for r in rs]
            marker = 'o' if v.endswith('@100') else 's'
            ax.scatter(x, y, color=f'C{i // 2}', marker=marker, s=12, alpha=0.4)
            ax.scatter([np.mean(x)], [np.mean(y)], color=f'C{i // 2}', marker=marker, s=50,
                       edgecolor='k', label=v)
        ax.axvline(float(crit[2:]), color='gray', ls=':', lw=1)
        ax.set_xlabel('false alarms actually observed on held-out folds [/min]')
        ax.set_title(title, fontsize=9)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel('detection rate in time [%]')
    axes[1].legend(fontsize=6, ncol=2, loc='lower right')
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def optimism_table(dirs: list[Path]) -> None:
    """同じモデル出力で、しきい値を検証データで選んだ場合 (summary.csv) と入れ子で選んだ場合の差."""
    print('\n== 楽観の大きさ: 予算 0.5 回/分。検証データで選択 → 入れ子で選択 (検出数/88, 実際の誤検出率), seed 平均')
    for v in NESTED_VARIANTS:
        naive_det, naive_fa, nest_det, nest_fa = [], [], [], []
        for d in dirs:
            sm = read_summary(d)
            nn = read_nested(d)
            if (v, '0.5') in sm:
                naive_det.append(int(sm[(v, '0.5')]['detected']))
                naive_fa.append(float(sm[(v, '0.5')]['fa_per_min']))
            nest_det.append(int(nn[(v, 'fa0.5')]['detected']))
            nest_fa.append(float(nn[(v, 'fa0.5')]['fa_per_min']))
        print(f'  {v:16s} 検出 {np.mean(naive_det):5.1f} → {np.mean(nest_det):5.1f}   '
              f'誤検出 {np.mean(naive_fa):.2f} → {np.mean(nest_fa):.2f}')


def frozen_check(bags, nested_dirs: list[Path], frozen_dirs: list[Path]) -> None:
    """凍結テスト: 入れ子で選んだしきい値 (予算 0.5) を、元の入力と停止後を凍結した入力の出力に適用する.

    旧締め切り (odom 停止) と新締め切り (人の停止) の両方で検出数を数える。
    """
    folds_cache = {}
    print('\n== 凍結テスト (しきい値は入れ子の内側で予算 0.5 回/分として選んだもの)')
    print('   検出数: 旧締め切り(odom 停止, /91) | 新締め切り(人の停止, /88) | 20mm 下り 旧締め切り(/10)  seed ごと')
    for v in ('cmd_vel@100', 'cmd_vel@200', 'odom@100', 'odom@200', 'both@100', 'both@200'):
        name, ep = v.split('@')
        res = defaultdict(list)
        for nd, fd in zip(nested_dirs, frozen_dirs):
            folds = folds_cache.setdefault(fd, json.loads((fd / 'folds.json').read_text()))
            chosen = read_nested(nd)[(v, 'fa0.5')]['chosen_thr_k'].split()
            for kind, variant in (('orig', v), ('frozen', f'{name}+frozen@{ep}')):
                npz = np.load(fd / 'oof' / f'{variant}.npz')
                counts = defaultdict(int)
                for b in bags:
                    thr, k = chosen[folds[b.rel]].split('/')
                    a = alarm(npz[b.rel.replace('/', '__')], float(thr), int(k), 10)
                    for dl in ('odom', 'stop'):
                        r = bag_detection(b, a, 10, 0.5, dl)
                        if 'onset' in r and not r['excluded']:
                            counts[dl] += r['detected']
                            if dl == 'odom' and 'step_20_down' in b.scenario:
                                counts['20down'] += r['detected']
                res[kind].append(counts)
        for kind in ('orig', 'frozen'):
            c = res[kind]
            print(f'  {v + (" 凍結" if kind == "frozen" else ""):18s} '
                  f'{[x["odom"] for x in c]} mean {np.mean([x["odom"] for x in c]):5.1f} | '
                  f'{[x["stop"] for x in c]} mean {np.mean([x["stop"] for x in c]):5.1f} | '
                  f'{[x["20down"] for x in c]}')


# --- 実験 8: 3 点の確認 (入れ子の評価のしきい値を使った bag ごとの集計) ---------------------

VEL_INPUTS = ['cmd_vel', 'odom', 'both']
STEP_KINDS = [f'step_{h}_{d}' for d in ('down', 'up') for h in (20, 50, 100, 150)]


def nested_rows(bags, nd: Path, variant: str, crit: str, oof_variant: str | None = None,
                deadline: str = 'stop') -> list[dict]:
    """入れ子で選んだ fold ごとのしきい値を、その fold の bag に当てた bag ごとの結果."""
    folds = json.loads((nd.parent / nd.name.removesuffix('_v3') / 'folds.json').read_text())
    chosen = read_nested(nd)[(variant, crit)]['chosen_thr_k'].split()
    # nested_seed*/oof の +frozen は凍結の実装を直す前のもの。直した後に作り直した frozen_seed* を使う
    # (元の設定の出力は両者で完全に一致することを確認済み)
    src = nd.parent / nd.name.removesuffix('_v3').replace('nested', 'frozen') if oof_variant else \
        nd.parent / nd.name.removesuffix('_v3')
    npz = np.load(src / 'oof' / f'{oof_variant or variant}.npz')
    rows = []
    for b in bags:
        thr, k = chosen[folds[b.rel]].split('/')
        r = bag_detection(b, alarm(npz[b.rel.replace('/', '__')], float(thr), int(k), 10), 10, 0.5, deadline)
        r['rel'], r['scenario'] = b.rel, b.scenario
        rows.append(r)
    return rows


def det_set(rows) -> set[str]:
    return {r['rel'] for r in rows if 'onset' in r and not r['excluded'] and r['detected']}


def fa_rate(rows) -> float:
    return sum(r['false_alarms'] for r in rows) / sum(r['free_time'] for r in rows) * 60


def sign_test_p(a: int, b: int) -> float:
    """両側の符号検定 (a 本は一方だけ、b 本は他方だけが検出)."""
    from math import comb
    n, m = a + b, min(a, b)
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(comb(n, i) for i in range(m + 1)) / 2 ** n)


def check_vel_vs_hx(bags, dirs: list[Path]) -> None:
    """確認 1: 入れ子の評価で、hx711 のみと速度入力ありの差は seed の揺れを超えるか."""
    print('\n== 確認 1: 入れ子の評価での 速度入力あり − hx711 のみ (同じエポック)')
    print('   Δ検出 (seed ごと), Δ誤検出率 (seed ごと), 一方だけが検出した bag 数 (3 seed 合計) と符号検定 p')
    for crit in ('fa0.5', 'fa1.0', 'det0.75'):
        print(f'  [{crit}]')
        for ep in (100, 200):
            base = [nested_rows(bags, d, f'hx711@{ep}', crit) for d in dirs]
            for vin in VEL_INPUTS:
                v = f'{vin}@{ep}'
                rows = [nested_rows(bags, d, v, crit) for d in dirs]
                dd = [len(det_set(r)) - len(det_set(b)) for r, b in zip(rows, base)]
                df = [fa_rate(r) - fa_rate(b) for r, b in zip(rows, base)]
                only_v = sum(len(det_set(r) - det_set(b)) for r, b in zip(rows, base))
                only_h = sum(len(det_set(b) - det_set(r)) for r, b in zip(rows, base))
                print(f'    {v:12s} Δ検出 {dd} 平均 {np.mean(dd):+5.1f} | Δ誤検出 {[round(x, 2) for x in df]} '
                      f'平均 {np.mean(df):+.2f} | 速度のみ {only_v:3d} / hx711 のみ {only_h:3d}  '
                      f'p={sign_test_p(only_v, only_h):.2f}')


def check_frozen(bags, dirs: list[Path]) -> None:
    """確認 2: 凍結テストで、hx711 のみに対する速度入力の改善が消えるか (予算 0.5 回/分)."""
    print('\n== 確認 2: 凍結テスト。検出数 旧締め切り(/91) と 新締め切り(/88)、誤検出率。予算 0.5 回/分、seed 平均')
    for ep in (100, 200):
        for v, oofv in [(f'hx711@{ep}', None)] + [(f'{x}@{ep}', o) for x in VEL_INPUTS
                                                  for o in (None, f'{x}+frozen@{ep}')]:
            out = {}
            for dl in ('odom', 'stop'):
                rs = [nested_rows(bags, d, v, 'fa0.5', oofv, dl) for d in dirs]
                out[dl] = [len(det_set(r)) for r in rs]
                out[dl + 'fa'] = np.mean([fa_rate(r) for r in rs])
            label = v + (' 凍結' if oofv else '')
            print(f'    {label:16s} 旧 {np.mean(out["odom"]):5.1f} {out["odom"]} | 新 {np.mean(out["stop"]):5.1f} '
                  f'{out["stop"]} | 誤検出(新) {out["stopfa"]:.3f}')


def check_step_kinds(bags, dirs: list[Path], path: Path) -> None:
    """確認 3: 段差の種類ごとの検出率 (新締め切り、入れ子の評価)."""
    variants = ['hx711@100', 'hx711@200', 'cmd_vel@100', 'odom@100', 'both@100', 'both@200', 'three_class@200']
    kinds_n = defaultdict(int)
    for b in bags:
        for kind in STEP_KINDS:
            if kind in b.scenario:
                kinds_n[kind] += 1
    for crit in ('fa0.5', 'fa1.0', 'det0.75'):
        print(f'\n== 確認 3: 段差の種類ごとの検出数 (新締め切り, 入れ子 {crit}, seed 平均 [seed ごと])')
        print('    ' + ' '.join(f'{k.removeprefix("step_"):>16s}' for k in STEP_KINDS))
        res = {}
        for v in variants:
            per = defaultdict(list)
            for d in dirs:
                rows = nested_rows(bags, d, v, crit)
                for kind in STEP_KINDS:
                    sel = [r for r in rows if kind in r['scenario'] and 'onset' in r and not r['excluded']]
                    per[kind].append((sum(r['detected'] for r in sel), len(sel)))
            res[v] = per
            print(f'  {v:16s}' + ' '.join(
                f'{np.mean([a for a, _ in per[k]]):4.1f}/{per[k][0][1]:<2d}{str([a for a, _ in per[k]]):>9s}'
                for k in STEP_KINDS))
        if crit == 'fa0.5':
            fig, ax = plt.subplots(figsize=(10, 3.4))
            w = 0.8 / len(variants)
            for i, v in enumerate(variants):
                rates = [[a / n * 100 for a, n in res[v][k]] for k in STEP_KINDS]
                x = np.arange(len(STEP_KINDS)) + (i - len(variants) / 2 + 0.5) * w
                ax.bar(x, [np.mean(r) for r in rates], w, color=f'C{i}', label=v)
                for xi, r in zip(x, rates):
                    ax.scatter([xi] * len(r), r, color='k', s=4, zorder=3)
            ax.set_xticks(np.arange(len(STEP_KINDS)))
            ax.set_xticklabels([f'{k.removeprefix("step_")}\n(n={res[variants[0]][k][0][1]})' for k in STEP_KINDS])
            ax.set_ylabel('detection rate in time [%]')
            ax.set_title('per step type, thresholds chosen for <= 0.5 FA/min by inner CV (bars: mean, dots: seeds)',
                         fontsize=9)
            ax.legend(fontsize=7, ncol=4)
            ax.set_ylim(0, 105)
            ax.grid(axis='y', alpha=0.3)
            fig.tight_layout()
            fig.savefig(path, dpi=150)
            plt.close(fig)


def main() -> None:
    FIGS.mkdir(parents=True, exist_ok=True)
    bags = load_dataset(DATASET, extra=['cmd_vel', 'odom'])
    deadline_fig(bags)
    start_fp_fig(bags)
    step20_fig(bags, RUNS / 'cmp_tasks' / 'oof' / 'contact_onset@100.npz')
    leak_check(bags, RUNS / 'cmp_vel_seed0')

    task_variants = [f'{t}@{e}' for t in ('contact_onset', 'three_class') for e in (100, 200)]
    seed_table([RUNS / 'cmp_tasks_v2'] + [RUNS / f'cmp_seed{s}_v2' for s in (1, 2, 3)],
               task_variants, 'contact_onset vs three_class', FIGS / 'seeds_tasks.png')
    vel_variants = [f'{c}@{e}' for c in ('hx711', 'cmd_vel', 'odom', 'both') for e in (100, 200)]
    vel_dirs = [RUNS / f'cmp_vel_seed{s}_v2' for s in (0, 1, 2)]
    seed_table(vel_dirs, vel_variants, '速度入力', FIGS / 'seeds_vel.png')
    scenario_fa(vel_dirs, vel_variants)

    # 確認 3 点
    seed_pairs([RUNS / 'cmp_tasks_v2'] + [RUNS / f'cmp_seed{s}_v2' for s in (1, 2, 3)])
    cmp_variants = ['hx711@200', 'cmd_vel@100', 'odom@100', 'both@200']
    # 実験 6 の図は当時の評価の定義 (誤検出に停止後のブレーキを含む、対象外の bag なし) で作ったもの。
    # detection.py の定義を変えた後に作り直すと数字が変わるので、MATCHED_FA=1 のときだけ作り直す
    if os.environ.get('MATCHED_FA') == '1':
        res = matched_fa(bags, [RUNS / f'cmp_vel_seed{s}' for s in (0, 1, 2)], cmp_variants)
        matched_fa_fig(res, cmp_variants, FIGS / 'matched_fa.png')
    step_detection(vel_dirs, cmp_variants, '0.5', FIGS / 'step_det_05.png')
    step_detection(vel_dirs, cmp_variants, '1.0', FIGS / 'step_det_10.png')

    # 実験 7: 入れ子の評価と凍結テスト
    nested_dirs = [RUNS / f'nested_seed{s}_v3' for s in (0, 1, 2)]
    nested_table(nested_dirs)
    nested_fig(nested_dirs, FIGS / 'nested.png')
    optimism_table(nested_dirs)
    frozen_check(bags, nested_dirs, [RUNS / f'frozen_seed{s}' for s in (0, 1, 2)])

    # 実験 8: 3 点の確認
    check_vel_vs_hx(bags, nested_dirs)
    check_frozen(bags, nested_dirs)
    check_step_kinds(bags, nested_dirs, FIGS / 'step_kinds.png')

    for src, dst in ((RUNS / 'cmp_tasks_v2' / 'curves.png', 'curves_tasks.png'),
                     (RUNS / 'cmp_vel_seed0_v2' / 'curves.png', 'curves_vel.png')):
        (FIGS / dst).write_bytes(src.read_bytes())


if __name__ == '__main__':
    main()
