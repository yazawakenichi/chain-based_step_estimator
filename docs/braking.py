"""制動距離: 停止ボタンを押してから odom が止まるまでに進んだ距離を bag ごとに求める.

    python3 docs/braking.py [データセットのディレクトリ]

- odom は db3 から元の周期のまま読み、|linear.x| を台形則で積分して距離にする
- 押した時刻: bag で最初に、走行中 (odom の速さが最高速の 50 % 以上) に押した停止ボタン
- 止まった時刻: 押した後で、odom の速さが STOP_V 未満になった最初の時刻
- 速度はシナリオ名 (..._02 / ..._05 / douro_05 など) の公称値でまとめる
結果は runs/report/braking.csv と標準出力。
"""

from __future__ import annotations

import csv
import re
import sys
from pathlib import Path

import numpy as np
from rosbags.highlevel import AnyReader
from rosbags.typesys import Stores, get_typestore

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dataset import read_stop_presses  # noqa: E402

DATASET = Path(sys.argv[1] if len(sys.argv) > 1 else
               '~/raspicat2/rosbags/chain/tsudanuma/tooi/dataset_circuit_v2').expanduser()
OUT = ROOT / 'runs' / 'report' / 'braking.csv'
STOP_V = 0.01       # [m/s] これ未満で止まったとみなす
MOVING_RATIO = 0.5  # 押した時点で最高速のこの割合以上なら「走行中に押した」とみなす
SPEED_RE = re.compile(r'_(0[25])(?:$|_)')


def read_odom(bag_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    with AnyReader([bag_dir], default_typestore=get_typestore(Stores.ROS2_HUMBLE)) as r:
        conns = [c for c in r.connections if c.topic == '/odom']
        rows = [((t - r.start_time) * 1e-9, r.deserialize(raw, c.msgtype).twist.twist.linear.x)
                for c, t, raw in r.messages(connections=conns)]
    rows.sort()
    return np.array([a for a, _ in rows]), np.array([b for _, b in rows])


def main() -> None:
    results = []
    for csv_path in sorted(DATASET.rglob('*_dataset.csv')):
        bag_dir = csv_path.parent
        rel = bag_dir.relative_to(DATASET).as_posix()
        scenario = bag_dir.parent.name
        m = SPEED_RE.search(scenario)
        speed = {'02': 0.2, '05': 0.5}[m.group(1)] if m else None
        t, v = read_odom(bag_dir)
        if len(t) < 2:
            continue
        s = np.abs(v)
        vmax = s.max()
        for p in read_stop_presses(bag_dir):
            i = np.searchsorted(t, p)
            if i >= len(t) or s[max(i - 1, 0)] < MOVING_RATIO * vmax:
                continue
            j = i + np.flatnonzero(s[i:] < STOP_V)
            if not len(j):
                break
            j = j[0]
            # 押した時刻から止まった時刻までを積分 (押した時刻の速度は直前の値で補う)
            tt = np.concatenate([[p], t[i:j + 1]])
            ss = np.concatenate([[s[max(i - 1, 0)]], s[i:j + 1]])
            dist = float(np.sum((ss[1:] + ss[:-1]) / 2 * np.diff(tt)))
            results.append(dict(bag=rel, scenario=scenario, speed=speed, v_at_press=float(ss[0]),
                                time_s=float(t[j] - p), dist_m=dist))
            break
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(results[0]))
        w.writeheader()
        w.writerows(results)

    print(f'走行中に停止ボタンを押した bag: {len(results)} 本 → {OUT}')
    for sp in (0.2, 0.5, None):
        rs = [r for r in results if r['speed'] == sp]
        if not rs:
            continue
        d = np.array([r['dist_m'] for r in rs]) * 100
        tm = np.array([r['time_s'] for r in rs])
        vp = np.array([r['v_at_press'] for r in rs])
        print(f'公称 {sp} m/s ({len(rs)} 本): 押した時の速度 中央値 {np.median(vp):.2f} m/s, '
              f'制動距離 中央値 {np.median(d):.1f} cm [{d.min():.1f}-{d.max():.1f}] (90%点 {np.percentile(d, 90):.1f}), '
              f'制動時間 中央値 {np.median(tm):.2f} s [{tm.min():.2f}-{tm.max():.2f}]')


if __name__ == '__main__':
    main()
