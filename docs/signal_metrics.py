"""チェーンの構成を比べるための、学習によらない信号の指標.

    python3 docs/signal_metrics.py [データセットのディレクトリ]

hx711 の波形だけで計算する (GRU は使わない)。構成を変えたデータにも同じスクリプトを回して比べる。

定義 (lv = 生値 - ベースライン。GRU の入力の level と同じ)
- ずれ Δ(t) = lv(t) - (直前 PRE 行の lv の平均)。PRE = 10 行 ≈ 0.9 秒
- 基準の揺れ σ(v): 平地の直進 (douro_choku_02 / _05) の定速区間での Δ の標準偏差。速度 v ごと
  定速区間 = 直近の走り出しから 2 秒以降，odom が公称速度の 80 % 以上，最初の停止ボタンより前
- ① 信号の大きさ: 接触してから DIST_SN 進むまでの |lv - 接触直前 PRE 行の平均| の最大 / σ
  (人の停止ボタンが DIST_SN より前の bag は数えない)
- ② 信号の早さ: |lv - 接触直前 PRE 行の平均| が K_SIGMA·σ を初めて超えるまでに進んだ距離。
  距離 d ごとに「d までに超えた割合」を出す。分母は人が止める前に d 進んだ bag
  (人が止めた後は減速が入力に現れるので見ない。K の曲線と同じ扱い)
- ③ 外乱の大きさ (段差なし)
    走り出し: 停止状態から動き出した後 START_WIN 秒の |lv - 動き出す直前 PRE 行の平均| の最大 / σ
    定速区間: |Δ| が K_SIGMA·σ を超えた回数 / 分 (平地・坂・段差 bag の接触前 1 秒より前)
接触の 1 秒前より後と，人が接触より前に停止ボタンを押した 3 本は使わない (評価の定義と同じ)。
旋回 (senkai_03) は基準の揺れがないので除く。

結果: runs/report/signal_metrics/{contact,start,cruise}.csv と標準出力
"""

from __future__ import annotations

import csv
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from rosbags.highlevel import AnyReader
from rosbags.typesys import Stores, get_typestore

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dataset import load_dataset  # noqa: E402
from estimator import raw_features  # noqa: E402

DATASET = Path(sys.argv[1] if len(sys.argv) > 1 else
               '~/raspicat2/rosbags/chain/tsudanuma/tooi/dataset_circuit_v2').expanduser()
OUT = ROOT / 'runs' / 'report' / 'signal_metrics'
BASELINE_N = 10
PRE = 10                       # 基準にする直前の行数 (≈0.9 秒)
K_SIGMA = 3.0                  # ② と ③ のしきい値 (σ の何倍)
DIST_SN = 0.10                 # ① を測る距離 [m]
DISTS = (0.05, 0.10, 0.15)     # ② の距離 [m]
START_WIN = 2.0                # ③ 走り出しを見る秒数 (走り出しの誤検出は 0.4〜1.9 秒後だった)
CRUISE_AFTER_START = 2.0       # 定速区間は走り出しからこの秒数以降
MOVE_V = 0.02                  # [m/s] これ以上で動いているとみなす
SPEED_RE = re.compile(r'_(0[235])$')


def nominal_speed(scenario: str) -> float | None:
    m = SPEED_RE.search(scenario)
    return {'02': 0.2, '03': 0.3, '05': 0.5}[m.group(1)] if m else None


def read_odom(bag_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    with AnyReader([bag_dir], default_typestore=get_typestore(Stores.ROS2_HUMBLE)) as r:
        conns = [c for c in r.connections if c.topic == '/odom']
        rows = [((t - r.start_time) * 1e-9, r.deserialize(raw, c.msgtype).twist.twist.linear.x)
                for c, t, raw in r.messages(connections=conns)]
    rows.sort()
    return np.array([a for a, _ in rows]), np.array([b for _, b in rows])


def per_row_odom(b) -> tuple[np.ndarray, np.ndarray]:
    """行ごとの odom の速さ (直前値) と，bag 先頭からの走行距離 [m] (元の周期で積分して補間)."""
    t, v = read_odom(ROOT_DS / b.rel)
    s = np.abs(v)
    cum = np.concatenate([[0.0], np.cumsum((s[1:] + s[:-1]) / 2 * np.diff(t))])
    idx = np.searchsorted(t, b.elapsed, side='right') - 1
    speed = np.where(idx >= 0, s[np.clip(idx, 0, None)], 0.0)
    return speed, np.interp(b.elapsed, t, cum)


def starts(speed: np.ndarray) -> list[int]:
    """停止 (MOVE_V 未満が PRE 行以上続いた) 状態から動き出した行."""
    moving = speed >= MOVE_V
    out = []
    for i in range(PRE, len(speed)):
        if moving[i] and not moving[i - PRE:i].any():
            out.append(i)
    return out


def rolling_delta(lv: np.ndarray) -> np.ndarray:
    """Δ(t) = lv(t) - 直前 PRE 行の平均。最初の PRE 行は NaN."""
    c = np.concatenate([[0.0], np.cumsum(lv)])
    d = np.full(len(lv), np.nan)
    i = np.arange(PRE, len(lv))
    d[i] = lv[i] - (c[i] - c[i - PRE]) / PRE
    return d


def cruise_mask(b, speed, v_nom, end_t) -> np.ndarray:
    m = speed >= 0.8 * v_nom
    # 直近の走り出しから CRUISE_AFTER_START 秒以降 (stop-and-go の再発進も除く)
    st = np.array([b.elapsed[0]] + [b.elapsed[i] for i in starts(speed)])
    last = st[np.searchsorted(st, b.elapsed, side='right') - 1]
    m &= b.elapsed >= last + CRUISE_AFTER_START
    m &= b.elapsed < end_t
    m[:BASELINE_N + PRE] = False
    return m


def area(b) -> str:
    if b.step_height is not None:
        return 'step'
    return 'slope' if b.scenario.startswith('sakamichi') else 'flat'


def main() -> None:
    global ROOT_DS
    ROOT_DS = DATASET.resolve()
    bags = load_dataset(DATASET)
    info = {}
    for b in bags:
        v_nom = nominal_speed(b.scenario.rsplit('/', 1)[-1])
        if v_nom is None or v_nom == 0.3:
            continue
        lv = raw_features(b.raw, BASELINE_N)[:, 0]
        speed, dist = per_row_odom(b)
        on = b.onset_index()
        t_on = b.elapsed[on] if on is not None else None
        press = b.stop_presses[b.stop_presses >= (t_on - 1.0 if t_on is not None else -np.inf)]
        t_press = press[0] if len(press) else b.elapsed[-1]
        if t_on is not None and t_press < t_on:
            continue  # 人が接触より前に押した (評価の対象外)
        # 段差なしとして使える区間の終わり: 接触の 1 秒前，なければ最初の停止ボタン
        end_t = (t_on - 1.0) if t_on is not None else t_press
        info[b.rel] = dict(b=b, v=v_nom, lv=lv, speed=speed, dist=dist, on=on, t_press=t_press, end_t=end_t)

    # 基準の揺れ σ(v)
    sigma = {}
    for v in (0.2, 0.5):
        ds = []
        for x in info.values():
            if x['b'].scenario.endswith(f'douro_choku_0{int(v * 10)}'):
                d = rolling_delta(x['lv'])
                ds.append(d[cruise_mask(x['b'], x['speed'], v, x['end_t'])])
        sigma[v] = float(np.nanstd(np.concatenate(ds)))
    print(f'基準の揺れ σ (平地直進の定速区間の Δ の標準偏差): 0.2 m/s {sigma[0.2]:.0f}, 0.5 m/s {sigma[0.5]:.0f}')

    OUT.mkdir(parents=True, exist_ok=True)
    # ①② 接触
    contact_rows = []
    for rel, x in info.items():
        b, on = x['b'], x['on']
        if on is None or on < PRE:
            continue
        ref = x['lv'][on - PRE:on].mean()
        dev = np.abs(x['lv'] - ref) / sigma[x['v']]
        travel = x['dist'] - x['dist'][on]
        obs = (np.arange(len(b)) >= on) & (b.elapsed < x['t_press'])
        d_press = float(np.interp(x['t_press'], b.elapsed, x['dist']) - x['dist'][on])
        win = obs & (travel <= DIST_SN)
        sn = float(dev[win].max()) if d_press >= DIST_SN else np.nan
        hit = np.flatnonzero(obs & (dev >= K_SIGMA))
        d_hit = float(travel[hit[0]]) if len(hit) else np.nan
        contact_rows.append(dict(bag=rel, height=b.step_height, dir=b.direction, speed=x['v'],
                                 sn_10cm=sn, dist_to_3sigma=d_hit, dist_observed=d_press))
    # ③ 走り出し
    start_rows = []
    for rel, x in info.items():
        b, lv = x['b'], x['lv']
        for i in starts(x['speed']):
            if i < BASELINE_N + PRE:
                continue
            t0 = b.elapsed[i]
            if t0 + START_WIN > x['end_t']:
                continue
            ref = lv[i - PRE:i].mean()
            w = (b.elapsed >= t0) & (b.elapsed <= t0 + START_WIN)
            start_rows.append(dict(bag=rel, area=area(b), speed=x['v'],
                                   amp=float(np.abs(lv[w] - ref).max() / sigma[x['v']])))
    # ③ 定速区間
    cruise_rows = []
    for rel, x in info.items():
        b = x['b']
        m = cruise_mask(b, x['speed'], x['v'], x['end_t'])
        if m.sum() < 2:
            continue
        over = (np.abs(rolling_delta(x['lv'])) >= K_SIGMA * sigma[x['v']]) & m
        n = int(np.sum(over[1:] & ~over[:-1]) + over[0])
        minutes = float(np.sum(np.diff(b.elapsed, prepend=b.elapsed[0])[m])) / 60
        cruise_rows.append(dict(bag=rel, area=area(b), speed=x['v'], n_over=n, minutes=minutes))

    for name, rows in (('contact', contact_rows), ('start', start_rows), ('cruise', cruise_rows)):
        with open(OUT / f'{name}.csv', 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)

    # 表示
    print(f'\n== ① 信号の大きさ (接触から {DIST_SN * 100:.0f} cm での最大のずれ / σ，中央値) と '
          f'② 信号の早さ ({K_SIGMA:.0f}σ を超えた割合．括弧は分母)')
    print(f'  {"段差":12s} {"速度":>4s} {"本数":>4s} {"①":>6s}   ' + '   '.join(f'{d * 100:.0f}cm' for d in DISTS))
    g = defaultdict(list)
    for r in contact_rows:
        g[(r['dir'], r['height'], r['speed'])].append(r)
    for k in sorted(g):
        rs = g[k]
        sn = np.array([r['sn_10cm'] for r in rs], dtype=float)
        cells = []
        for d in DISTS:
            den = [r for r in rs if r['dist_observed'] >= d]
            num = [r for r in den if r['dist_to_3sigma'] <= d]
            cells.append(f'{100 * len(num) / len(den):3.0f}% ({len(den):2d})' if den else '   - (  0)')
        snm = f'{np.nanmedian(sn):6.1f}' if np.isfinite(sn).any() else '     -'
        print(f'  {k[1]:>3} mm {k[0]:4s}   {k[2]:.1f} {len(rs):4d} {snm}   ' + '  '.join(cells))
    for v in (0.2, 0.5):
        rs = [r for r in contact_rows if r['speed'] == v]
        cells = []
        for d in DISTS:
            den = [r for r in rs if r['dist_observed'] >= d]
            num = [r for r in den if r['dist_to_3sigma'] <= d]
            cells.append(f'{100 * len(num) / len(den):3.0f}% ({len(den):2d})' if den else '-')
        sn = np.array([r['sn_10cm'] for r in rs], dtype=float)
        print(f'  {"全段差":10s}   {v:.1f} {len(rs):4d} {np.nanmedian(sn):6.1f}   ' + '  '.join(cells))

    print(f'\n== ③ 外乱: 走り出し {START_WIN:.0f} 秒の最大のずれ / σ')
    for a in ('flat', 'slope', 'step'):
        for v in (0.2, 0.5):
            amp = np.array([r['amp'] for r in start_rows if r['area'] == a and r['speed'] == v])
            if len(amp):
                print(f'  {a:5s} {v:.1f}: {len(amp):3d} 回  中央値 {np.median(amp):5.1f}  '
                      f'{K_SIGMA:.0f}σ 超え {100 * np.mean(amp >= K_SIGMA):3.0f}%')
    print(f'== ③ 外乱: 定速区間で |Δ| が {K_SIGMA:.0f}σ を超えた回数 / 分')
    for a in ('flat', 'slope', 'step'):
        for v in (0.2, 0.5):
            rs = [r for r in cruise_rows if r['area'] == a and r['speed'] == v]
            if rs:
                n, mins = sum(r['n_over'] for r in rs), sum(r['minutes'] for r in rs)
                print(f'  {a:5s} {v:.1f}: {len(rs):3d} 本 {mins:5.1f} 分  {n:4d} 回  {n / mins:5.2f} 回/分')
    print(f'\n→ {OUT}')


if __name__ == '__main__':
    main()
