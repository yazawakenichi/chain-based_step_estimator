"""学習しない (または簡単な) 判定方法を、compare.py と同じ分割・同じ評価に載せる.

    python3 baselines.py <データセットのディレクトリ> --into runs/report/final_seed0
    python3 compare.py <データセットのディレクトリ> --from runs/report/final_seed0   # まとめて評価し直す

compare.py の出力ディレクトリ (folds.json と config.json) を読み、同じ外側・内側の分割で各方法の
「接触らしさ」[0, 1] を作って oof/<方法>@0.npz と inner/<方法>@0/fold*.npz に書き足す。
その後 compare.py --from で評価し直せば、GRU と同じ表 (summary.csv, nested_summary.csv) に並ぶ。

接触らしさを [0, 1] にしておくのは、しきい値の候補 (detection.DEFAULT_THRESHOLDS) と
連続行数 k の選び方を GRU と全く同じにするため。変換は単調なので、判定そのものは
「スコア >= しきい値」が k 行続いたら警報、と同じ。変換の目盛りは学習用の bag だけから決める。

方法:
  thr_level  荷重のベースライン (起動直後の中央値) からの増加量そのもの。
             チェーンが段差に触れると、上り・下りとも荷重が増える
  thr_rise   直近 約 1 秒の最小値からの荷重の増加量 (走行中のゆっくりしたずれを除いたもの)
  thr_abs    荷重のベースラインからのずれの絶対値 (上り段差で荷重が減る場合にも反応する)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from compare import assign_folds, save_npz
from dataset import Bag, load_dataset
from estimator import raw_features

# スコアを [0, 1] に移すときの目盛り: 学習用 bag の接触前の走行区間でのスコアのこの分位点を 0.5 に置く
SCALE_QUANTILE = 99.9


def level_score(bag: Bag, baseline_n: int) -> np.ndarray:
    """ベースラインからの荷重の増加量 [T] (因果的)."""
    return raw_features(bag.raw, baseline_n)[:, 0]


RISE_WINDOW = 11  # 約 1 秒 (1 行 ≈ 0.092 s)


def rise_score(bag: Bag, baseline_n: int) -> np.ndarray:
    """直近 RISE_WINDOW 行の最小値からの荷重の増加量 [T] (因果的).

    走行中は荷重がゆっくりずれていく (接触前でも中央値で +2 万ほど) ので、
    起動直後の値ではなく直近の値を基準にして、ずれの影響を受けにくくしたもの。
    """
    x = level_score(bag, baseline_n)
    pad = np.r_[np.full(RISE_WINDOW - 1, x[0]), x]
    win = np.lib.stride_tricks.sliding_window_view(pad, RISE_WINDOW)
    return x - win.min(axis=1)


METHODS = {
    'thr_level': level_score,
    'thr_rise': rise_score,
    'thr_abs': lambda b, n: np.abs(level_score(b, n)),
}


def free_frames(bag: Bag, baseline_n: int) -> slice:
    """接触前の走行区間 (誤検出を数える区間とほぼ同じ) の行."""
    onset = bag.onset_index()
    return slice(baseline_n, onset if onset is not None else len(bag))


def fit_scale(train: list[Bag], score, baseline_n: int) -> float:
    s = np.concatenate([score(b, baseline_n)[free_frames(b, baseline_n)] for b in train])
    q = float(np.percentile(s, SCALE_QUANTILE))
    return q if q > 0 else 1.0


def to_unit(s: np.ndarray, q: float) -> np.ndarray:
    """[-inf, inf] → [0, 1] の単調な変換。s = q が 0.5、s = 2q が 1 (それ以上は 1)."""
    return np.clip(s / (2 * q), 0.0, 1.0)


def predict(train: list[Bag], val: list[Bag], score, baseline_n: int) -> dict[str, np.ndarray]:
    q = fit_scale(train, score, baseline_n)
    return {b.rel: to_unit(score(b, baseline_n), q) for b in val}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument('dataset_dir', type=Path)
    p.add_argument('--into', type=Path, required=True, help='compare.py の出力ディレクトリ (分割を合わせて書き足す)')
    p.add_argument('--methods', default=','.join(METHODS), help=f'カンマ区切り (候補: {", ".join(METHODS)})')
    p.add_argument('--baseline-n', type=int, default=10)
    args = p.parse_args()

    cfg = json.loads((args.into / 'config.json').read_text())
    folds = json.loads((args.into / 'folds.json').read_text())
    seed, inner_folds = cfg['seed'], cfg.get('inner_folds', 0)
    bags = [b for b in load_dataset(args.dataset_dir, exclude=cfg.get('exclude', []), min_len=args.baseline_n + 1)
            if b.rel in folds]
    n_folds = max(folds.values()) + 1
    for name in args.methods.split(','):
        score = METHODS[name]
        oof = {}
        for f in range(n_folds):
            train = [b for b in bags if folds[b.rel] != f]
            oof.update(predict(train, [b for b in bags if folds[b.rel] == f], score, args.baseline_n))
            if inner_folds:
                # compare.py と同じ乱数で内側の分割を作る
                inner_assign = assign_folds(train, inner_folds, np.random.default_rng(seed * 1000 + f))
                inner = {}
                for g in range(inner_folds):
                    inner.update(predict([b for b in train if inner_assign[b.rel] != g],
                                         [b for b in train if inner_assign[b.rel] == g], score, args.baseline_n))
                save_npz(args.into / 'inner' / f'{name}@0' / f'fold{f}.npz', inner)
        save_npz(args.into / 'oof' / f'{name}@0.npz', oof)
        print(f'{name}: {len(oof)} bags → {args.into}')


if __name__ == '__main__':
    main()
