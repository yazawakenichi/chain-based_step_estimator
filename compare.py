"""学習のさせ方 (タスク・オプション・エポック数) を交差検証で比較する.

    python3 compare.py <データセットのディレクトリ>
    python3 compare.py <dir> --config 'state=--task contact_state' --config 'multi=--task step_multitask'

bag をシナリオごとに層別して --folds 分割し、どの設定も同じ分割で学習・評価する。
全 bag がちょうど 1 回ずつ検証に回るので、全 bag の検証結果 (out-of-fold) をまとめて評価できる。
--eval-epochs のエポックでも途中のモデルを評価するので、エポック数も同時に比べられる
(best.ckpt のように検証データでエポックを選ぶと成績が甘く出るため、エポックも固定値として比べる)。

評価は「検出したら止まる」前提の接触検出 (detection.py)。
接触確率のしきい値と連続行数 k を振り、誤検出率が --fa-budgets [回/分] 以下での最大の検出率を比べる。
この選び方は検証データでしきい値を決めているので甘い。--inner-folds を付けると入れ子の交差検証にし、
外側の各 fold の学習用 bag だけで内側の交差検証を回してしきい値と k を決め、外側の検証 fold に適用する
(nested_summary.csv)。

--frozen-extra を付けると、追加の入力 (速度など) を停止ボタン以降は押す直前の値で固定した入力でも推論する
(設定名に +frozen を付けて出す)。人の停止操作が入力に現れることによるリークの確認用。
"""

from __future__ import annotations

import argparse
import csv
import json
import shlex
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from dataset import Bag, load_dataset
from detection import (best_under_budget, contact_prob, evaluate_detection, human_stop_time, pareto,
                       summarize, sweep)
from estimator import predict_sequence
from tasks import get_task
from train import SCRIPT_DIR, build_parser, train_model

DEFAULT_CONFIGS = [f'{t}=--task {t}' for t in ('contact_state', 'contact_onset', 'three_class', 'step_multitask')]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument('dataset_dir', type=Path)
    p.add_argument('--config', action='append', default=None, metavar='NAME=ARGS',
                   help='比較する設定。ARGS は train.py のオプション (複数可)。\n'
                        f'既定: 4 タスクすべて ({", ".join(c.split("=")[0] for c in DEFAULT_CONFIGS)})')
    p.add_argument('--common', default='', help="全設定に共通で足す train.py のオプション (例: '--hidden 32')")
    p.add_argument('--folds', type=int, default=5)
    p.add_argument('--seed', type=int, default=0, help='分割と学習の乱数')
    p.add_argument('--eval-epochs', default='25,50,100,200',
                   help='評価するエポック (カンマ区切り。--epochs より大きいものは無視)')
    p.add_argument('--fa-budgets', default='0.2,0.5,1.0', help='許容する誤検出率 [回/分] (カンマ区切り)')
    p.add_argument('--det-targets', default='0.65,0.75',
                   help='入れ子の評価で揃える検出率 (カンマ区切り)。内側で検出率がこれ以上の中で誤検出率が最小の点を選ぶ')
    p.add_argument('--inner-folds', type=int, default=0,
                   help='入れ子の交差検証の内側の分割数 (0 で入れ子にしない)。学習回数が (1 + この値) 倍になる')
    p.add_argument('--frozen-extra', action='store_true',
                   help='追加の入力を停止ボタン以降は押す直前の値で固定した推論もする (リークの確認用)')
    p.add_argument('--tolerance', type=float, default=0.5, help='正解の接触時刻より何秒前までの検出を許すか')
    p.add_argument('--exclude', action='append', default=[])
    p.add_argument('--out', type=Path, default=None, help='既定: runs/compare_<日時>')
    p.add_argument('--from', dest='from_dir', type=Path, default=None,
                   help='学習せず、前回の出力ディレクトリの oof/*.npz から評価だけやり直す (評価の定義を変えたとき用)')
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    return p.parse_args()


def assign_folds(bags: list[Bag], n_folds: int, rng: np.random.Generator) -> dict[str, int]:
    """シナリオごとに bag を順に各 fold へ配る。fold の大きさが揃うよう配り始めの fold をずらしていく."""
    by_scenario: dict[str, list[Bag]] = defaultdict(list)
    for b in bags:
        by_scenario[b.scenario].append(b)
    folds, start = {}, 0
    for scenario in sorted(by_scenario):
        group = by_scenario[scenario]
        for i, j in enumerate(rng.permutation(len(group))):
            folds[group[j].rel] = (start + i) % n_folds
        start += len(group)
    return folds


def freeze_after_stop(bag: Bag) -> dict[str, np.ndarray]:
    """接触した bag の追加の入力を、人の停止 (detection.human_stop_time) 以降は押す直前の値で固定する.

    「人が止めなかったら」入力がどうだったかの近似。接触しない bag と、人が止めていない bag はそのまま。
    """
    stop_t = human_stop_time(bag)
    if stop_t is None:
        return bag.extra
    i = int(np.searchsorted(bag.elapsed, stop_t, side='left'))
    out = {}
    for k, v in bag.extra.items():
        v = v.copy()
        if 0 < i < len(v):
            v[i:] = v[i - 1]
        out[k] = v
    return out


def fit_predict(train_args: argparse.Namespace, task, heads, targets: dict, train_bags: list[Bag],
                val_bags: list[Bag], eval_epochs: list[int], seed_key: int, device, frozen: bool = False):
    """train_bags で学習し、eval_epochs の時点で val_bags を推論する.

    → {エポック: {bag: 接触確率}}, frozen=True なら停止後の入力を固定したときの同じもの (そうでなければ None)
    """
    torch.manual_seed(seed_key)
    rng = np.random.default_rng(seed_key)
    pred = {ep: {} for ep in eval_epochs}
    pred_frozen = {ep: {} for ep in eval_epochs} if frozen else None

    def on_epoch(epoch, model, row, loss_fn, feat_cfg):
        if epoch not in pred:
            return
        model.eval()
        for b in val_bags:
            probs = predict_sequence(model, b.raw, feat_cfg, device, b.extra)
            pred[epoch][b.rel] = contact_prob(probs[task.onset_head])
            if frozen:
                probs = predict_sequence(model, b.raw, feat_cfg, device, freeze_after_stop(b))
                pred_frozen[epoch][b.rel] = contact_prob(probs[task.onset_head])

    train_model(train_args, task, heads, train_bags, targets, device, rng, on_epoch)
    return pred, pred_frozen


def run_config(name: str, train_args: argparse.Namespace, bags: list[Bag], folds: dict[str, int],
               n_folds: int, eval_epochs: list[int], seed: int, device, inner_folds: int = 0,
               frozen: bool = False):
    """各 bag を、それを含まない fold で学習したモデルで推論する.

    → (oof, oof_frozen, inner)
      oof        {エポック: {bag: 接触確率}}
      oof_frozen 同上で停止後の入力を固定したもの (frozen=False なら None)
      inner      {エポック: {外側の fold: {bag: 接触確率}}} 外側の fold の学習用 bag を内側で交差検証したもの
                 (inner_folds=0 なら None)
    """
    task = get_task(train_args.task)
    heads = task.build_heads(bags)
    targets = {b.rel: task.make_targets(b, heads) for b in bags}
    oof = {ep: {} for ep in eval_epochs}
    oof_frozen = {ep: {} for ep in eval_epochs} if frozen else None
    inner = {ep: {} for ep in eval_epochs} if inner_folds else None
    for f in range(n_folds):
        t0 = time.time()
        train_bags = [b for b in bags if folds[b.rel] != f]
        val_bags = [b for b in bags if folds[b.rel] == f]
        pred, pred_frozen = fit_predict(train_args, task, heads, targets, train_bags, val_bags,
                                        eval_epochs, seed * 1000 + f, device, frozen)
        for ep in eval_epochs:
            oof[ep].update(pred[ep])
            if frozen:
                oof_frozen[ep].update(pred_frozen[ep])
        if inner_folds:
            inner_assign = assign_folds(train_bags, inner_folds, np.random.default_rng(seed * 1000 + f))
            for ep in eval_epochs:
                inner[ep][f] = {}
            for g in range(inner_folds):
                pred, _ = fit_predict(
                    train_args, task, heads, targets,
                    [b for b in train_bags if inner_assign[b.rel] != g],
                    [b for b in train_bags if inner_assign[b.rel] == g],
                    eval_epochs, seed * 1000 + f * 100 + g + 1, device)
                for ep in eval_epochs:
                    inner[ep][f].update(pred[ep])
        print(f'  [{name}] fold {f + 1}/{n_folds} ({len(train_bags)} train / {len(val_bags)} val'
              + (f', 内側 {inner_folds} 分割' if inner_folds else '') + f') {time.time() - t0:.0f}s', flush=True)
    return oof, oof_frozen, inner


def plot_curves(path: Path, curves: dict[str, list[dict]], budgets: list[float]) -> None:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 5.5))
    configs = list(dict.fromkeys(v.split('@')[0] for v in curves))
    styles = ['-', '--', '-.', ':']
    epochs = sorted({int(v.split('@')[1]) for v in curves})
    for variant, pts in curves.items():
        cfg, ep = variant.split('@')
        color = f'C{configs.index(cfg) % 10}'
        ls = styles[epochs.index(int(ep)) % len(styles)]
        ax.step([p['fa_per_min'] for p in pts], [p['detection_rate'] for p in pts],
                where='post', color=color, ls=ls, lw=1.2, label=variant)
    for b in budgets:
        ax.axvline(b, color='gray', lw=0.6, ls=':')
    ax.set_xlim(0, max(budgets) * 2)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel('false alarms [/min]')
    ax.set_ylabel('detection rate (in time)')
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7, ncol=2, loc='lower right')
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    budgets = [float(x) for x in args.fa_budgets.split(',')]
    if args.from_dir:
        reanalyze(args, budgets)
        return
    configs = []
    for c in args.config or DEFAULT_CONFIGS:
        name, _, cfg_args = c.partition('=')
        train_args = build_parser().parse_args(
            [str(args.dataset_dir), *shlex.split(args.common), *shlex.split(cfg_args)])
        train_args.log_every = 0
        configs.append((name, cfg_args, train_args))
    baseline_ns = {t.baseline_n for _, _, t in configs}
    if len(baseline_ns) != 1:
        raise SystemExit('--baseline-n は全設定で同じにする (警報を出さない先頭の行数が変わり公平でなくなるため)')
    warmup = baseline_ns.pop()

    extra = sorted({e for _, _, t in configs for e in t.extra})
    bags = load_dataset(args.dataset_dir, configs[0][2].column, args.exclude, min_len=warmup + 1, extra=extra)
    rng = np.random.default_rng(args.seed)
    folds = assign_folds(bags, args.folds, rng)
    max_epochs = max(t.epochs for _, _, t in configs)
    eval_epochs = sorted({e for e in map(int, args.eval_epochs.split(',')) if e <= max_epochs} | {max_epochs})

    out_dir = args.out or SCRIPT_DIR / 'runs' / f'compare_{time.strftime("%Y%m%d-%H%M%S")}'
    (out_dir / 'oof').mkdir(parents=True, exist_ok=True)
    (out_dir / 'config.json').write_text(json.dumps({
        **{k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        'configs': {n: a for n, a, _ in configs}, 'eval_epochs': eval_epochs,
    }, indent=2, ensure_ascii=False))
    (out_dir / 'folds.json').write_text(json.dumps(folds, indent=2))
    print(f'bags={len(bags)} (接触あり {sum(b.onset_index() is not None for b in bags)}) folds={args.folds} eval_epochs={eval_epochs}')
    print(f'out: {out_dir}')

    device = torch.device(args.device)
    oofs: dict[str, dict[str, np.ndarray]] = {}
    inners: dict[str, dict[int, dict[str, np.ndarray]]] = {}
    for name, _, train_args in configs:
        eps = [e for e in eval_epochs if e <= train_args.epochs]
        frozen = args.frozen_extra and bool(train_args.extra)
        oof, oof_frozen, inner = run_config(name, train_args, bags, folds, args.folds, eps, args.seed, device,
                                            args.inner_folds, frozen)
        for ep in eps:
            for variant, preds in ((f'{name}@{ep}', oof[ep]),
                                   (f'{name}+frozen@{ep}', oof_frozen[ep] if frozen else None)):
                if preds is None:
                    continue
                oofs[variant] = preds
                save_npz(out_dir / 'oof' / f'{variant}.npz', preds)
            if inner is not None:
                inners[f'{name}@{ep}'] = inner[ep]
                for f, preds in inner[ep].items():
                    save_npz(out_dir / 'inner' / f'{name}@{ep}' / f'fold{f}.npz', preds)

    analyze(out_dir, bags, oofs, warmup, args.tolerance, budgets)
    if inners:
        analyze_nested(out_dir, bags, folds, oofs, inners, warmup, args.tolerance, budgets, det_targets(args))


def det_targets(args: argparse.Namespace) -> list[float]:
    return [float(x) for x in args.det_targets.split(',')]


def save_npz(path: Path, preds: dict[str, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **{rel.replace('/', '__'): p for rel, p in preds.items()})


def load_npz(path: Path, bags: list[Bag]) -> dict[str, np.ndarray]:
    npz = np.load(path)
    return {b.rel: npz[b.rel.replace('/', '__')] for b in bags if b.rel.replace('/', '__') in npz}


def variant_key(variant: str, order: list[str]) -> tuple:
    """学習時と同じ並び (config.json の設定の順 → エポック → +frozen は元の直後) にするためのキー."""
    name, ep = variant.split('@')
    base = name.split('+')[0]
    # baselines.py で足した設定 (config.json にない) は後ろに並べる
    pos = order.index(base) if base in order else len(order)
    return pos, base, int(ep), name != base


def reanalyze(args: argparse.Namespace, budgets: list[float]) -> None:
    """--from: 保存済みの oof/*.npz から評価だけやり直す (学習しない)."""
    src = args.from_dir
    cfg = json.loads((src / 'config.json').read_text())
    warmup = build_parser().parse_args(
        [str(args.dataset_dir), *shlex.split(cfg.get('common', ''))]).baseline_n
    bags = load_dataset(args.dataset_dir, exclude=cfg.get('exclude', []), min_len=warmup + 1)
    order = list(cfg['configs'])
    oofs = {p.stem: load_npz(p, bags) for p in sorted(src.glob('oof/*.npz'), key=lambda p: variant_key(p.stem, order))}
    inners = {d.name: {int(p.stem.removeprefix('fold')): load_npz(p, bags) for p in d.glob('fold*.npz')}
              for d in sorted((src / 'inner').glob('*@*'), key=lambda d: variant_key(d.name, order))}
    folds = json.loads((src / 'folds.json').read_text())
    out_dir = args.out or src
    out_dir.mkdir(parents=True, exist_ok=True)
    analyze(out_dir, bags, oofs, warmup, args.tolerance, budgets)
    if inners:
        analyze_nested(out_dir, bags, folds, oofs, inners, warmup, args.tolerance, budgets, det_targets(args))


def analyze(out_dir: Path, bags: list[Bag], oofs: dict[str, dict[str, np.ndarray]], warmup: int,
            tolerance: float, budgets: list[float]) -> None:
    """接触確率 (out-of-fold) から指標・表・グラフを作り out_dir に書く."""
    n_contact = sum(b.onset_index() is not None for b in bags)
    summary_rows, per_bag_rows, scenario_rows, curves = [], [], [], {}
    table = []
    for variant, oof in oofs.items():
        points = sweep(bags, oof, warmup, tolerance)
        curves[variant] = pareto(points)
        default, _ = evaluate_detection(bags, oof, 0.5, 3, warmup, tolerance)
        summary_rows.append({'variant': variant, 'budget': 'default', 'thr': 0.5, 'k': 3, **default})
        line = [variant, f'{default["detection_rate"]:.1%} / {default["fa_per_min"]:.2f}']
        for budget in budgets:
            op = best_under_budget(points, budget)
            if op is None:
                line.append('-')
                continue
            summary_rows.append({'variant': variant, 'budget': budget, **op})
            line.append(f'{op["detection_rate"]:.1%} (thr={op["thr"]:.2f} k={op["k"]})')
            _, rows = evaluate_detection(bags, oof, op['thr'], op['k'], warmup, tolerance)
            per_bag_rows += [{'variant': variant, 'budget': budget, **r} for r in rows]
            by_scn = defaultdict(list)
            for r in rows:
                by_scn[r['scenario']].append(r)
            for scn, rs in sorted(by_scn.items()):
                contact = [r for r in rs if 'onset' in r]
                scenario_rows.append({
                    'variant': variant, 'budget': budget, 'scenario': scn, 'bags': len(rs),
                    'detected': sum(r['detected'] for r in contact) if contact else '',
                    'contact_bags': len(contact) if contact else '',
                    'false_alarms': sum(r['false_alarms'] for r in rs),
                    'free_minutes': round(sum(r['free_time'] for r in rs) / 60, 2),
                })
        table.append(line)

    write_csv(out_dir / 'summary.csv', summary_rows)
    write_csv(out_dir / 'per_bag.csv', per_bag_rows)
    write_csv(out_dir / 'by_scenario.csv', scenario_rows)
    write_csv(out_dir / 'curves.csv', [{'variant': v, **p} for v, pts in curves.items() for p in pts])
    plot_curves(out_dir / 'curves.png', curves, budgets)

    header = ['variant', 'default 検出率 / 誤検出[/min]'] + [f'誤検出≤{b}/min の検出率' for b in budgets]
    widths = [max(len(str(r[i])) for r in [header] + table) for i in range(len(header))]
    print(f'\n接触あり {n_contact} bag (うち人の停止が接触より前で対象外 {summary_rows[0]["n_excluded"]})、接触前の走行 {summary_rows[0]["free_minutes"]:.1f} 分'
          f' (default は thr=0.5 k=3)')
    for r in [header] + table:
        print('  '.join(str(c).ljust(w) for c, w in zip(r, widths)))
    print(f'\nout: {out_dir}')




def area_of(scenario: str) -> str:
    """誤検出を区間別に数えるための分類: 坂 / 平地 / 段差 (の接触前)."""
    return 'slope' if 'sakamichi' in scenario else 'flat' if 'seijo' in scenario else 'step'


def choose_point(points: list[dict], kind: str, value: float) -> dict:
    """内側の結果からしきい値と k を選ぶ.

    kind='fa'  誤検出率 <= value の中で検出率が最大 (なければ誤検出率が最小の点)
    kind='det' 検出率 >= value の中で誤検出率が最小 (なければ検出率が最大の点)
    """
    if kind == 'fa':
        op = best_under_budget(points, value)
        return op or min(points, key=lambda p: (p['fa_per_min'], -p['detection_rate']))
    ok = [p for p in points if p['detection_rate'] >= value]
    if ok:
        return min(ok, key=lambda p: (p['fa_per_min'], -p['detection_rate']))
    return max(points, key=lambda p: (p['detection_rate'], -p['fa_per_min']))


def inner_score(op: dict, kind: str, value: float) -> tuple:
    """エポックを選ぶときの内側の点の良さ (大きいほど良い)。choose_point と同じ優先順位."""
    if kind == 'fa':
        ok = op['fa_per_min'] <= value
        return (1, op['detection_rate'], -op['fa_per_min']) if ok else (0, -op['fa_per_min'], op['detection_rate'])
    ok = op['detection_rate'] >= value
    return (1, -op['fa_per_min'], op['detection_rate']) if ok else (0, op['detection_rate'], -op['fa_per_min'])


def nested_row(variant: str, criterion: str, per_bag: list[dict], chosen: list[str]) -> dict:
    s = summarize(per_bag)
    fa, mins = defaultdict(int), defaultdict(float)
    for r in per_bag:
        fa[area_of(r['scenario'])] += r['false_alarms']
        mins[area_of(r['scenario'])] += r['free_time'] / 60
    return {'variant': variant, 'criterion': criterion, **s,
            **{f'fa_{g}_per_min': fa[g] / mins[g] if mins[g] else float('nan') for g in ('slope', 'flat', 'step')},
            'chosen_thr_k': ' '.join(chosen)}


def nested_line(row: dict) -> list[str]:
    return [row['variant'], row['criterion'], f'{row["detected"]}/{row["n_contact_bags"]}',
            f'{row["fa_per_min"]:.2f}', f'{row["fa_slope_per_min"]:.2f}',
            f'{row["fa_flat_per_min"]:.2f}', f'{row["fa_step_per_min"]:.2f}']


def analyze_nested(out_dir: Path, bags: list[Bag], folds: dict[str, int], oofs: dict, inners: dict,
                   warmup: int, tolerance: float, budgets: list[float], targets: list[float]) -> None:
    """入れ子の評価: 外側の各 fold で、内側の結果だけからしきい値と k を選び、外側の検証 fold に適用する.

    検証 fold のラベルはしきい値の選択に一切使わないので、誤検出の予算や検出率の目標を
    実際に守れたかどうかも分かる (守れないこともある)。
    "+frozen" の設定は、元の設定の内側の結果で選んだしきい値をそのまま使う。
    """
    n_folds = max(folds.values()) + 1
    criteria = [('fa', b) for b in budgets] + [('det', t) for t in targets]
    rows_out, table = [], []
    for variant, oof in oofs.items():
        name, ep = variant.split('@')
        inner = inners.get(f'{name.split("+")[0]}@{ep}')
        if inner is None:
            continue
        for kind, value in criteria:
            per_bag, chosen = [], []
            for f in range(n_folds):
                inner_bags = [b for b in bags if folds[b.rel] != f]
                op = choose_point(sweep(inner_bags, inner[f], warmup, tolerance), kind, value)
                chosen.append(f'{op["thr"]:.2f}/{op["k"]}')
                _, rows = evaluate_detection([b for b in bags if folds[b.rel] == f], oof,
                                             op['thr'], op['k'], warmup, tolerance)
                per_bag += rows
            row = nested_row(variant, f'{kind}{value}', per_bag, chosen)
            rows_out.append(row)
            table.append(nested_line(row))

    # エポックも内側で選ぶ (@sel): 外側の各 fold で、全エポックの内側の結果から (エポック, しきい値, k) を選ぶ
    epochs_of = defaultdict(list)
    for v in inners:
        name, ep = v.split('@')
        epochs_of[name].append(int(ep))
    sweeps = {}
    for name in dict.fromkeys(v.split('@')[0] for v in oofs):
        base = name.split('+')[0]
        if base not in epochs_of:
            continue
        eps = sorted(epochs_of[base])
        if len(eps) < 2 or not all(f'{name}@{e}' in oofs for e in eps):
            continue
        for kind, value in criteria:
            per_bag, chosen = [], []
            for f in range(n_folds):
                inner_bags = [b for b in bags if folds[b.rel] != f]
                cands = []
                for e in eps:
                    key = (base, e, f)
                    if key not in sweeps:
                        sweeps[key] = sweep(inner_bags, inners[f'{base}@{e}'][f], warmup, tolerance)
                    cands.append((e, choose_point(sweeps[key], kind, value)))
                e, op = max(cands, key=lambda c: inner_score(c[1], kind, value))
                chosen.append(f'{e}:{op["thr"]:.2f}/{op["k"]}')
                _, rows = evaluate_detection([b for b in bags if folds[b.rel] == f], oofs[f'{name}@{e}'],
                                             op['thr'], op['k'], warmup, tolerance)
                per_bag += rows
            row = nested_row(f'{name}@sel', f'{kind}{value}', per_bag, chosen)
            rows_out.append(row)
            table.append(nested_line(row))
    write_csv(out_dir / 'nested_summary.csv', rows_out)
    header = ['variant', '基準', '検出', '誤検出/min', '坂', '平地', '段差前']
    widths = [max(len(str(r[i])) for r in [header] + table) for i in range(len(header))]
    print('\n入れ子の評価 (しきい値と k は内側の交差検証だけで選び、外側の検証 fold に適用)')
    print('  基準: fa<x> = 内側で誤検出率 <= x の中で検出率最大, det<x> = 内側で検出率 >= x の中で誤検出率最小')
    for r in [header] + table:
        print('  ' + '  '.join(str(c).ljust(w) for c, w in zip(r, widths)))


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


if __name__ == '__main__':
    main()
