"""bag_labeler が出力した *_dataset.csv を読み込む."""

from __future__ import annotations

import csv
import fnmatch
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

DEFAULT_COLUMN = '/hx711/raw/data'
# --extra の短縮名 → 'トピック|フィールド'
EXTRA_ALIASES = {
    'cmd_vel': '/cmd_vel|linear.x',
    'cmd_yaw': '/cmd_vel|angular.z',
    'odom': '/odom|twist.twist.linear.x',
    'odom_yaw': '/odom|twist.twist.angular.z',
}
# 停止ボタン (bag_labeler の既定と同じ /joy の buttons[5] >= 0.5)。データ収集時に人がロボットを止めた時刻
STOP_TOPIC = '/joy'
STOP_BUTTON = 5
STOP_THRESHOLD = 0.5
# シナリオのディレクトリ名から段差の高さと向きを取る (例: step_150_up_choku_02)
STEP_RE = re.compile(r'step_(\d+)_(up|down)')


@dataclass
class Bag:
    rel: str                  # データセットのルートからの bag ディレクトリの相対パス
    scenario: str             # bag の親ディレクトリ (例: ijo/step_150_up_choku_02)
    elapsed: np.ndarray       # [T] bag 先頭からの秒
    raw: np.ndarray           # [T] センサ生値 (float64)
    label: np.ndarray         # [T] bag_labeler のラベル (0: 区間外, 1: 接触〜odom 停止, 2: 停止後)
    step_height: int | None   # 段差の高さ [mm]。段差のないシナリオは None
    direction: str | None     # 'up' / 'down'。段差のないシナリオは None
    # db3 から読んだ追加の入力 (--extra) {'トピック|フィールド': [T]}。受信前は 0
    extra: dict[str, np.ndarray] = field(default_factory=dict)
    # 停止ボタンを押した時刻 [s] (bag 先頭から)。評価の締め切りに使う
    stop_presses: np.ndarray = field(default_factory=lambda: np.zeros(0))

    def __len__(self) -> int:
        return len(self.raw)

    def onset_index(self) -> int | None:
        """最初に接触した (label != 0 になった) 行。接触しない bag は None."""
        nz = np.flatnonzero(self.label != 0)
        return int(nz[0]) if len(nz) else None


def load_bag(csv_path: Path, root: Path, column: str = DEFAULT_COLUMN) -> Bag:
    elapsed, raw, label = [], [], []
    with open(csv_path, newline='') as f:
        reader = csv.DictReader(f)
        if column not in reader.fieldnames:
            raise ValueError(f'{csv_path}: 列 {column} がない (列: {reader.fieldnames})')
        for row in reader:
            # 基準トピック以外の列を指定したとき、まだ受信していない行は空欄になる
            if row[column] == '':
                continue
            elapsed.append(float(row['elapsed']))
            raw.append(float(row[column]))
            label.append(int(row['label']))

    bag_dir = csv_path.parent
    rel = bag_dir.relative_to(root).as_posix()
    scenario = bag_dir.parent.relative_to(root).as_posix()
    m = STEP_RE.search(scenario)
    return Bag(
        rel=rel,
        scenario=scenario,
        elapsed=np.asarray(elapsed, dtype=np.float64),
        raw=np.asarray(raw, dtype=np.float64),
        label=np.asarray(label, dtype=np.int64),
        step_height=int(m.group(1)) if m else None,
        direction=m.group(2) if m else None,
    )


def resolve_extra(specs: list[str]) -> list[str]:
    return [EXTRA_ALIASES.get(s, s) for s in specs]


def read_extra(bag_dir: Path, elapsed: np.ndarray, specs: list[str]) -> dict[str, np.ndarray]:
    """db3 から 'トピック|フィールド' の値を読み、CSV の各行の時刻での直前値 {spec: [T]} を返す.

    CSV の elapsed は bag 先頭からの秒 (bag_labeler と同じ基準)。まだ受信していない行は 0
    (起動直後は止まっている前提)。
    """
    from rosbags.highlevel import AnyReader
    from rosbags.typesys import Stores, get_typestore

    parsed = [s.split('|', 1) for s in specs]
    topics = {t for t, _ in parsed}
    series: dict[str, tuple[list[int], list]] = {t: ([], []) for t in topics}
    with AnyReader([bag_dir], default_typestore=get_typestore(Stores.ROS2_HUMBLE)) as reader:
        start = reader.start_time
        conns = [c for c in reader.connections if c.topic in topics]
        missing = topics - {c.topic for c in conns}
        if missing:
            raise ValueError(f'{bag_dir}: トピック {sorted(missing)} がない')
        for conn, t, raw in reader.messages(connections=conns):
            series[conn.topic][0].append(t)
            series[conn.topic][1].append(reader.deserialize(raw, conn.msgtype))
    row_ns = start + np.round(elapsed * 1e9).astype(np.int64)
    out = {}
    for spec, (topic, fld) in zip(specs, parsed):
        ts, msgs = series[topic]
        order = np.argsort(ts, kind='stable')
        ts = np.asarray(ts, dtype=np.int64)[order]
        vals = np.array([_get_field(msgs[i], fld) for i in order], dtype=np.float64)
        # 行の時刻以前に記録された最後のメッセージ (未来のメッセージは使わない)
        idx = np.searchsorted(ts, row_ns, side='right') - 1
        ok = idx >= 0
        out[spec] = np.zeros(len(elapsed))
        out[spec][ok] = vals[idx[ok]]
    return out


def read_stop_presses(bag_dir: Path) -> np.ndarray:
    """停止ボタンが押された (STOP_THRESHOLD をまたいで上がった) 時刻 [s] の一覧."""
    from rosbags.highlevel import AnyReader
    from rosbags.typesys import Stores, get_typestore

    with AnyReader([bag_dir], default_typestore=get_typestore(Stores.ROS2_HUMBLE)) as reader:
        conns = [c for c in reader.connections if c.topic == STOP_TOPIC]
        msgs = [((t - reader.start_time) * 1e-9, reader.deserialize(raw, c.msgtype).buttons)
                for c, t, raw in reader.messages(connections=conns)]
    msgs.sort(key=lambda m: m[0])
    t = np.array([m[0] for m in msgs])
    pressed = np.array([len(b) > STOP_BUTTON and b[STOP_BUTTON] >= STOP_THRESHOLD for b in (m[1] for m in msgs)])
    if len(t) < 2:
        return np.zeros(0)
    return t[1:][pressed[1:] & ~pressed[:-1]]


def _get_field(msg, path: str) -> float:
    for name in path.split('.'):
        msg = getattr(msg, name)
    return float(msg)


def load_dataset(root: Path, column: str = DEFAULT_COLUMN,
                 exclude: list[str] | None = None, min_len: int = 1,
                 extra: list[str] | None = None) -> list[Bag]:
    """root 以下の *_dataset.csv をすべて読む.

    exclude には bag の相対パスに対する fnmatch パターンを渡す (例: 'sakamichi/*')。
    extra には db3 から追加で読む 'トピック|フィールド' (または EXTRA_ALIASES の短縮名) を渡す。
    """
    extra = resolve_extra(extra or [])
    root = root.expanduser().resolve()
    bags = []
    for csv_path in sorted(root.rglob('*_dataset.csv')):
        rel = csv_path.parent.relative_to(root).as_posix()
        if any(fnmatch.fnmatch(rel, pat) or fnmatch.fnmatch(rel, pat.rstrip('/') + '/*')
               for pat in exclude or []):
            continue
        bag = load_bag(csv_path, root, column)
        if extra:
            bag.extra = read_extra(csv_path.parent, bag.elapsed, extra)
        bag.stop_presses = read_stop_presses(csv_path.parent)
        if len(bag) < min_len:
            print(f'[skip] {rel}: {len(bag)} 行しかない')
            continue
        bags.append(bag)
    if not bags:
        raise SystemExit(f'{root} 以下に *_dataset.csv がない')
    return bags
