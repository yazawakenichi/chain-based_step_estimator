"""評価指標とプロット (train.py / predict.py 共通)."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from dataset import Bag
from detection import alarm, contact_prob, evaluate_detection, format_summary
from estimator import StepRNN, predict_sequence, raw_features
from tasks import IGNORE, Head, Task


def classification_metrics(y_true: np.ndarray, y_pred: np.ndarray, classes: tuple[str, ...]) -> dict:
    keep = y_true != IGNORE
    y_true, y_pred = y_true[keep], y_pred[keep]
    n = len(classes)
    cm = np.zeros((n, n), dtype=np.int64)
    np.add.at(cm, (y_true, y_pred), 1)
    per_class = {}
    f1s = []
    for i, c in enumerate(classes):
        tp = cm[i, i]
        prec = tp / cm[:, i].sum() if cm[:, i].sum() else 0.0
        rec = tp / cm[i].sum() if cm[i].sum() else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        per_class[c] = {'precision': float(prec), 'recall': float(rec), 'f1': float(f1),
                        'support': int(cm[i].sum())}
        if cm[i].sum():
            f1s.append(f1)
    return {
        'accuracy': float(np.trace(cm) / cm.sum()) if cm.sum() else 0.0,
        'macro_f1': float(np.mean(f1s)) if f1s else 0.0,
        'per_class': per_class,
        'confusion': cm.tolist(),  # 行: 正解, 列: 予測
        'classes': list(classes),
    }


def evaluate(model: StepRNN, bags: list[Bag], task: Task, heads: list[Head], feat_cfg: dict,
             device, tolerance: float = 0.5, onset_k: int = 3, threshold: float = 0.5
             ) -> tuple[dict, dict[str, dict[str, np.ndarray]]]:
    """→ (指標, {bag: {ヘッド名: 確率 [T, C]}})."""
    model.eval()
    preds = {b.rel: predict_sequence(model, b.raw, feat_cfg, device, b.extra) for b in bags}
    targets = {b.rel: task.make_targets(b, heads) for b in bags}
    metrics = {'heads': {}}
    for h in heads:
        y_true = np.concatenate([targets[b.rel][h.name] for b in bags])
        y_pred = np.concatenate([preds[b.rel][h.name].argmax(-1) for b in bags])
        metrics['heads'][h.name] = classification_metrics(y_true, y_pred, h.classes)
    p_contact = {b.rel: contact_prob(preds[b.rel][task.onset_head]) for b in bags}
    summary, rows = evaluate_detection(bags, p_contact, threshold, onset_k, feat_cfg['baseline_n'], tolerance)
    metrics['onset'] = {'threshold': threshold, 'k': onset_k, 'tolerance': tolerance, **summary}
    metrics['onset_per_bag'] = rows
    return metrics, preds


def format_metrics(metrics: dict) -> str:
    lines = []
    for name, m in metrics['heads'].items():
        lines.append(f'[{name}] acc={m["accuracy"]:.3f} macro_f1={m["macro_f1"]:.3f}')
        w = max(len(c) for c in m['classes'])
        lines.append('  ' + ' ' * w + '  ' + ' '.join(f'{c[:8]:>8}' for c in m['classes'])
                     + '   recall  precision')
        for c, row in zip(m['classes'], m['confusion']):
            pc = m['per_class'][c]
            lines.append(f'  {c:>{w}}  ' + ' '.join(f'{v:>8}' for v in row)
                         + f'   {pc["recall"]:.3f}   {pc["precision"]:.3f}')
    o = metrics['onset']
    lines.append(f'[onset thr={o["threshold"]} k={o["k"]}] {format_summary(o)}')
    return '\n'.join(lines)


def write_predictions_csv(path: Path, bag: Bag, probs: dict[str, np.ndarray], heads: list[Head]) -> None:
    cols = [f'{h.name}/{c}' for h in heads for c in h.classes]
    with open(path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['elapsed', 'raw', 'label'] + cols)
        p = np.concatenate([probs[h.name] for h in heads], axis=1)
        for t in range(len(bag)):
            w.writerow([f'{bag.elapsed[t]:.6f}', int(bag.raw[t]), int(bag.label[t])]
                       + [f'{v:.4f}' for v in p[t]])


LABEL_COLORS = {1: '#f4a261', 2: '#e76f51'}


def plot_bag(path: Path, bag: Bag, probs: dict[str, np.ndarray], task: Task, heads: list[Head],
             feat_cfg: dict, onset: dict | None = None, alarm_: np.ndarray | None = None) -> None:
    """onset は detection.bag_detection() の結果、alarm_ は警報の行 (青い帯で描く)."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    t = bag.elapsed
    fig, axes = plt.subplots(len(heads) + 1, 1, figsize=(10, 2.2 * (len(heads) + 1)), sharex=True)
    level = raw_features(bag.raw, feat_cfg['baseline_n'])[:, 0]
    ax = axes[0]
    ax.plot(t, level, lw=1, color='k')
    ax.set_ylabel('raw - baseline')
    targets = task.make_targets(bag, heads)
    for ax in axes:
        for lab, color in LABEL_COLORS.items():
            ax.fill_between(t, 0, 1, where=bag.label == lab, color=color, alpha=0.25,
                            transform=ax.get_xaxis_transform(), step='post', lw=0)
        if alarm_ is not None:
            ax.fill_between(t, 0, 0.06, where=alarm_, color='tab:blue', alpha=0.8,
                            transform=ax.get_xaxis_transform(), step='post', lw=0)
    for ax, h in zip(axes[1:], heads):
        p = probs[h.name]
        for i, c in enumerate(h.classes):
            if len(h.classes) == 2 and i == 0:
                continue  # 2 クラスは陽性側だけ描く
            ax.plot(t, p[:, i], lw=1, label=c)
        y = targets[h.name].astype(float)
        y[y == IGNORE] = np.nan
        if len(h.classes) == 2:
            ax.plot(t, y, color='k', lw=1, ls=':', label='target')
        else:
            ax.plot(t, y / (len(h.classes) - 1), color='k', lw=1, ls=':', label='target (scaled)')
        ax.set_ylim(-0.05, 1.05)
        ax.set_ylabel(h.name)
        ax.legend(loc='upper left', fontsize=7, ncol=len(h.classes) + 1)
    axes[-1].set_xlabel('elapsed [s]')
    title = bag.rel
    if onset:
        if 'onset' in onset:
            status = 'ok' if onset['detected'] else 'late' if onset['late'] else 'miss'
            if onset['detected']:
                status += f' delay={onset["delay"]:+.2f}s'
        else:
            status = 'no contact'
        title += f'  [{status}, false alarms={onset["false_alarms"]}]'
    fig.suptitle(title, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


def save_reports(out_dir: Path, bags: list[Bag], preds: dict, metrics: dict, task: Task,
                 heads: list[Head], feat_cfg: dict, plot: bool = True) -> None:
    """bag ごとの予測 CSV と (plot=True なら) プロットを out_dir に書く."""
    pred_dir = out_dir / 'predictions'
    pred_dir.mkdir(parents=True, exist_ok=True)
    onsets = {r['bag']: r for r in metrics['onset_per_bag']}
    o = metrics['onset']
    for b in bags:
        stem = b.rel.replace('/', '__')
        write_predictions_csv(pred_dir / f'{stem}.csv', b, preds[b.rel], heads)
        if plot:
            a = alarm(contact_prob(preds[b.rel][task.onset_head]), o['threshold'], o['k'], feat_cfg['baseline_n'])
            plot_bag(pred_dir / f'{stem}.png', b, preds[b.rel], task, heads, feat_cfg, onsets[b.rel], a)
