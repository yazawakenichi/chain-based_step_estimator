"""接触検出 (= 検出したら止まる) としての評価.

検出規則 (オンラインでも同じに使える因果的な規則):
  接触確率 p_contact が thr 以上の行が k 行続いている間を「警報」とする。先頭 warmup 行は判定しない。

bag ごとの判定:
  間に合った (detected)  接触 (label != 0 の最初の行) の tolerance 秒前 〜 締め切り のどこかで警報が出ている
  締め切り                人の停止 (接触の 1 秒前以降で最初に停止ボタンを押した時刻)。押していなければ
                          odom 停止 (label 1 の終わり)。押した後はロボットが減速し、その加速度や速度の変化を
                          モデルが拾えてしまう (リーク) ので、それ以降の警報は「検出できた」に数えない。
                          deadline='odom' で旧定義 (odom 停止) になる (リークの確認用)
  対象外 (excluded)       人の停止が接触より前の bag。接触した時点で既に減速が始まっていて、
                          「人が止める前に検出できるか」を試せないので検出率の計算から外す
  誤検出 (false alarm)    接触の tolerance 秒前より前で警報が立ち上がった回数。接触しない bag は全区間が対象。
                          ただし停止ボタンを押してから BRAKE_SECONDS 秒は数えない
                          (ロボットは既に止まりつつあり、そこで警報が出ても余計に止まることはないため)
  誤検出率は「誤検出の回数 / 数えた区間の走行時間」[回/分] で数える (bag の長さの違いに左右されないように)。
"""

from __future__ import annotations

import numpy as np

from dataset import Bag

DEFAULT_THRESHOLDS = tuple(np.round(np.arange(0.05, 0.96, 0.05), 2))
DEFAULT_KS = (1, 2, 3, 4, 5, 6, 8)
# 停止ボタンを押してから誤検出を数えない時間 [s] (押してから odom が止まるまでは中央値 0.7 秒)
BRAKE_SECONDS = 2.0


def contact_prob(probs: np.ndarray) -> np.ndarray:
    """ヘッドの確率 [T, C] → 接触確率 [T] (クラス 0 以外の確率の和)."""
    return 1.0 - probs[:, 0]


def alarm(p_contact: np.ndarray, thr: float, k: int, warmup: int) -> np.ndarray:
    """各行が警報か (その行までの k 行がすべて thr 以上。先頭 warmup 行は数えない)."""
    pos = p_contact >= thr
    pos[:warmup] = False
    # k 行の窓の陽性の数が k なら、その k 行が続けて陽性
    counts = np.convolve(pos.astype(np.int32), np.ones(k, dtype=np.int32))[:len(pos)]
    return counts >= k


def human_stop_time(bag: Bag) -> float | None:
    """データ収集時に人が接触を見てロボットを止めた時刻 (接触の 1 秒前以降で最初の停止ボタン)."""
    onset = bag.onset_index()
    if onset is None:
        return None
    presses = bag.stop_presses[bag.stop_presses >= bag.elapsed[onset] - 1.0]
    return float(presses[0]) if len(presses) else None


def bag_detection(bag: Bag, alarm_: np.ndarray, warmup: int, tolerance: float, deadline: str = 'stop') -> dict:
    t = bag.elapsed
    onset = bag.onset_index()
    # 誤検出を数える行: 先頭 warmup 行の後、接触の tolerance 秒前まで。停止ボタンの後 BRAKE_SECONDS 秒は除く
    counted = np.zeros(len(bag), dtype=bool)
    counted[warmup:len(bag) if onset is None else int(np.searchsorted(t, t[onset] - tolerance))] = True
    for p in bag.stop_presses:
        counted[(t >= p) & (t < p + BRAKE_SECONDS)] = False
    a = alarm_ & counted
    rises = np.flatnonzero(a & ~np.r_[False, a[:-1]])
    row = {
        'bag': bag.rel,
        'scenario': bag.scenario,
        'false_alarms': int(len(rises)),
        'free_time': float(np.diff(t, prepend=t[0])[counted].sum()),
        'first_false_alarm': float(t[rises[0]]) if len(rises) else None,
    }
    if onset is None:
        return row
    window_start = int(np.searchsorted(t, t[onset] - tolerance))
    label1 = np.flatnonzero(bag.label == 1)
    end = int(label1[-1]) if len(label1) else onset
    stop_t = human_stop_time(bag)
    if deadline == 'stop' and stop_t is not None:
        if stop_t < t[onset]:
            row.update({'onset': float(t[onset]), 'excluded': True, 'detected': False, 'delay': None, 'late': False})
            return row
        end = min(end, int(np.searchsorted(t, stop_t, side='right')) - 1)
    hits = np.flatnonzero(alarm_[window_start:end + 1])
    row.update({
        'onset': float(t[onset]),
        'excluded': False,
        'deadline': float(t[end]),
        'detected': bool(len(hits)),
        # 接触前から警報が続いていた場合は負になる (最大 -tolerance)
        'delay': float(t[window_start + hits[0]] - t[onset]) if len(hits) else None,
        'late': bool(not len(hits) and alarm_[end + 1:].any()),
    })
    return row


def summarize(rows: list[dict]) -> dict:
    contact = [r for r in rows if 'onset' in r and not r['excluded']]
    delays = np.array([r['delay'] for r in contact if r['detected']])
    free_min = sum(r['free_time'] for r in rows) / 60
    n_fa = sum(r['false_alarms'] for r in rows)
    return {
        'n_contact_bags': len(contact),
        'n_excluded': sum(r.get('excluded', False) for r in rows),
        'detected': sum(r['detected'] for r in contact),
        'detection_rate': sum(r['detected'] for r in contact) / len(contact) if contact else float('nan'),
        'late': sum(r['late'] for r in contact),
        'false_alarms': n_fa,
        'free_minutes': free_min,
        'fa_per_min': n_fa / free_min if free_min else float('nan'),
        'fa_bags': sum(r['false_alarms'] > 0 for r in rows),
        'delay_median': float(np.median(delays)) if len(delays) else None,
        'delay_max': float(delays.max()) if len(delays) else None,
    }


def evaluate_detection(bags: list[Bag], p_contact: dict[str, np.ndarray], thr: float, k: int,
                       warmup: int, tolerance: float, deadline: str = 'stop') -> tuple[dict, list[dict]]:
    rows = [bag_detection(b, alarm(p_contact[b.rel], thr, k, warmup), warmup, tolerance, deadline) for b in bags]
    return summarize(rows), rows


def sweep(bags: list[Bag], p_contact: dict[str, np.ndarray], warmup: int, tolerance: float,
          thresholds=DEFAULT_THRESHOLDS, ks=DEFAULT_KS, deadline: str = 'stop') -> list[dict]:
    return [{'thr': float(thr), 'k': k, **evaluate_detection(bags, p_contact, thr, k, warmup, tolerance, deadline)[0]}
            for k in ks for thr in thresholds]


def best_under_budget(points: list[dict], fa_budget: float) -> dict | None:
    """誤検出率が fa_budget [回/分] 以下の中で検出率が最大の点 (同率なら遅れの中央値が小さい方)."""
    ok = [p for p in points if p['fa_per_min'] <= fa_budget]
    if not ok:
        return None
    return max(ok, key=lambda p: (p['detection_rate'], -(p['delay_median'] if p['delay_median'] is not None else 1e9)))


def pareto(points: list[dict]) -> list[dict]:
    """誤検出率を増やさずに検出率を上げられない点だけを、誤検出率の昇順で返す."""
    out, best = [], -1.0
    for p in sorted(points, key=lambda p: (p['fa_per_min'], -p['detection_rate'])):
        if p['detection_rate'] > best:
            out.append(p)
            best = p['detection_rate']
    return out


def format_summary(s: dict) -> str:
    d = (f' delay median={s["delay_median"]:+.2f}s max={s["delay_max"]:+.2f}s'
         if s['delay_median'] is not None else '')
    return (f'detected={s["detected"]}/{s["n_contact_bags"]} ({s["detection_rate"]:.1%}) late={s["late"]} '
            f'false_alarms={s["false_alarms"]} ({s["fa_per_min"]:.2f}/min, {s["fa_bags"]} bags){d}')
