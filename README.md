# chain-based_step_estimator

[bag_labeler](../bag_labeler) が出力した `*_dataset.csv` (hx711 の生値 + ラベル) から、
チェーンと段差の接触を推定する RNN (単方向 GRU/LSTM) を学習してチェックポイントを作る。

## セットアップ

```bash
pip install -r requirements.txt
```

## 学習

```bash
python3 train.py ~/raspicat2/rosbags/chain/tsudanuma/tooi/dataset_circuit_v2
./train.bash                       # train.bash の TARGET_DIR を使う
./train.bash <ディレクトリ> --task step_multitask
```

指定ディレクトリ以下の `*_dataset.csv` を再帰的に読む。シナリオ (bag の親ディレクトリ、
例: `ijo/step_150_up_choku_02`) ごとに bag 単位で train/val に分ける。

| オプション | 既定 | 内容 |
|---|---|---|
| `--task` | `contact_onset` | 推定対象 (下表) |
| `--val-ratio` | `0.2` | 検証に回す bag の割合。**`0` で全データ学習** (検証なし、最終エポックを保存) |
| `--extra` | | db3 から追加で読む入力 (複数可)。`cmd_vel` / `odom` / `cmd_yaw` / `odom_yaw` または `'トピック\|フィールド'` (下記「特徴量」) |
| `--exclude` | | 除外する bag の相対パス (fnmatch、複数可)。例: `--exclude 'sakamichi/*'` |
| `--epochs` / `--batch-size` / `--lr` | 200 / 16 / 1e-3 | |
| `--rnn` / `--hidden` / `--layers` / `--dropout` | gru / 64 / 2 / 0.1 | |
| `--baseline-n` | `10` | ベースラインに使う先頭のサンプル数 (約 0.92 s) |
| `--crop` | | 学習時に系列の先頭をランダムに切り落とす (走り出しの誤検出が増えるので既定では使わない) |
| `--class-weight` | | クラス頻度の逆数で損失を重み付けする (陽性に倒れやすくなるので既定では使わない) |
| `--seed` | `0` | 分割と初期値の乱数 |
| `--threshold` / `--onset-k` / `--tolerance` | 0.5 / 3 / 0.5 | 接触検出の評価 (下記) |

`python3 train.py -h` で全オプションを表示する。

### タスク

| `--task` | ヘッド | 教師 |
|---|---|---|
| `contact_state` | contact (2) | 0 vs 1+2 (接触しているか) |
| `contact_onset` | contact (2) | 0 vs 1。label 2 の行は損失・評価から外す |
| `three_class` | phase (3) | label 0 / 1 / 2 をそのまま |
| `step_multitask` | contact (2), height, direction (2) | contact は 0 vs 1+2。高さ・向きはディレクトリ名 (`step_<高さ>_<up\|down>`) から取り、接触中の行だけで学習する |

タスクを足すときは `tasks.py` に「ヘッドを作る関数」と「bag から教師を作る関数」を書いて
`register(Task(...))` する。教師を `IGNORE` にした行は消すのではなく損失から外すので、時系列は途切れない。

## 出力

`runs/<日時>_<タスク>/` (`--out`, `--name` で変更可) に保存する。

| ファイル | 内容 |
|---|---|
| `best.ckpt` | 検証で onset ヘッドの macro F1 が最高のエポック (検証ありのときだけ) |
| `last.ckpt` | 最終エポック |
| `config.json` / `split.json` | 引数 / train・val の bag 一覧 |
| `history.csv` | エポックごとの損失と検証の指標 |
| `metrics.json` | best.ckpt での検証の指標 |
| `val/predictions/` | 検証 bag ごとの確率 CSV とプロット |

ckpt には重みのほか、タスク名・ヘッド・特徴量の正規化パラメータ・モデル構成・分割が入っているので、
ckpt 単体で推論できる。

### 評価指標

- ヘッドごとの混同行列 (行: 正解, 列: 予測)、recall / precision、macro F1
- **onset** (接触検出、検出したら止まる前提。定義は `detection.py`):
  接触確率 (クラス 0 以外の確率の和) が `--threshold` (既定 0.5) 以上の行が `--onset-k` 行 (既定 3)
  続いている間を「警報」とする。先頭 `baseline_n` 行は判定しない
  - `detected`: 接触の `--tolerance` 秒 (既定 0.5) 前 〜 締め切り に警報が出た。`delay` = 最初の警報 - 接触。
    締め切りはデータ収集時に人が停止ボタン (`/joy` の buttons[5]) を押した時刻
    (押していなければ odom 停止 = label 1 の終わり)。押した後はロボットが減速し、
    その変化をモデルが拾えてしまう (リーク) ので、それ以降の警報は検出に数えない
  - `late`: 締め切りより後にしか警報が出なかった
  - 人の停止が接触より前の bag は、接触時点で既に減速していて試せないので検出率の計算から外す (`n_excluded`)
  - `false_alarms`: 接触の `tolerance` 秒前より前で警報が立ち上がった回数。停止ボタンを押してから 2 秒は数えない
    (止まりつつあるときの警報は実害がないため)。数えた区間の走行時間で割って [回/分] でも出す

## 比較 (交差検証)

```bash
python3 compare.py <データセットのディレクトリ>                       # 4 タスクを比較
python3 compare.py <dir> --config 'gru=--rnn gru' --config 'lstm=--rnn lstm' --common '--task step_multitask'
```

bag をシナリオごとに層別して `--folds` (既定 5) 分割し、全設定を同じ分割で学習・評価する。
全 bag がちょうど 1 回ずつ検証に回るので、検証 24 bag の 1 回分割より結果のばらつきが小さい。

- `--config NAME=ARGS`: 比較する設定 (ARGS は train.py のオプション)。既定は 4 タスク
- `--eval-epochs`: 1 回の学習の途中のエポックでも評価する (既定 25,50,100,200)。
  best.ckpt のように検証データでエポックを選ぶと成績が甘く出るので、エポック数も固定値として比べる
- `--inner-folds 4`: しきい値と k を入れ子の交差検証で選ぶ。外側の各 fold の学習用 bag だけで内側の交差検証を回し、
  その出力で選んだしきい値を外側の検証 fold に適用する (`nested_summary.csv`)。検証データでしきい値を選ぶ楽観がなくなる。
  学習回数は (1 + 内側の分割数) 倍
  - エポックが複数あるときは、エポックも内側で選んだ結果を `<設定>@sel` として出す (エポックの決め打ちによる楽観もなくす)
- `--frozen-extra`: 接触した bag の追加の入力 (速度など) を、人の停止以降は押す直前の値で固定した推論もする
  (設定名に `+frozen`)。人の停止操作が入力に現れるリークの確認用
- `--from DIR`: 学習せず、前回の出力の `oof/*.npz` から評価だけやり直す (評価の定義を変えたとき用)
- `--fa-budgets`: 許容する誤検出率 [回/分] (既定 0.2,0.5,1.0)。しきい値と k を振って、
  誤検出率がこれ以下になる中で検出率が最大の点を選ぶ (見逃しを優先して減らすため)

出力 (`runs/compare_<日時>/`):

| ファイル | 内容 |
|---|---|
| `summary.csv` | 設定 × 予算ごとの検出率・誤検出率・遅れ・選ばれたしきい値と k |
| `curves.png` / `curves.csv` | 誤検出率 vs 検出率の曲線 |
| `by_scenario.csv` | シナリオ別の検出数・誤検出数 (どこで負けているか) |
| `per_bag.csv` | bag ごとの結果 |
| `oof/<設定>@<エポック>.npz` | 全 bag の検証時の接触確率 (評価のやり直し用) |
| `folds.json` | 分割 |

しきい値と k も全 bag で選んでいるので、数字そのものは少し甘い。設定どうしの比較に使う。
接触ありの bag は約 90 本なので、検出率の差が数 % (1 bag ≒ 1.1%) なら誤差のうち。

### 学習しない方法との比較 (`baselines.py`)

```bash
python3 baselines.py <dir> --into runs/report/final_seed0   # compare.py の出力に書き足す
python3 compare.py <dir> --from runs/report/final_seed0     # GRU と同じ表で評価し直す
```

compare.py の出力 (folds.json) と同じ外側・内側の分割で、しきい値の規則のスコアを `oof/<方法>@0.npz` と
`inner/<方法>@0/` に書き足す。しきい値と k は GRU と同じ候補から同じ選び方で選ぶ。

| 方法 | スコア |
|---|---|
| `thr_level` | ベースラインからの荷重の増加量 (GRU の入力の level と同じ) |
| `thr_rise` | 直近約 1 秒の最小値からの荷重の増加量 |

## 推論

```bash
python3 predict.py runs/xxx/best.ckpt <データセットのディレクトリ> [--only-val]
```

ckpt のディレクトリの `predict_<データセット名>/` に確率 CSV・プロット・`metrics.json` を出す。
全データで学習した ckpt を別のデータセットで評価するときに使う。

オンライン (1 サンプルずつ) では `StreamingEstimator` を使う。特徴量は因果的なので、
bag 全体を一度に推論したときと同じ値になる。

```python
from estimator import StreamingEstimator
est = StreamingEstimator('runs/xxx/best.ckpt')
probs = est.update(hx711_raw)   # {'contact': array([p_free, p_contact])}
# --extra 付きで学習した ckpt は、ckpt の features['extra'] の順に値も渡す
probs = est.update(hx711_raw, extra=[cmd_vel_linear_x])
```

## 特徴量

hx711 の生値は bag ごとにオフセットが数万違うので、そのままは使わない。

- `level`: 生値 - ベースライン (先頭 `baseline_n` サンプルの中央値。揃うまではそれまでの中央値)
- `diff`: 前サンプルとの差

- `--extra` を付けると、その値と前サンプルとの差を足す (例: `--extra cmd_vel` → `/cmd_vel` の `linear.x`)。
  CSV には入っていないので、学習時に db3 から読み、CSV の各行の時刻での直前値を使う (元の CSV は書き換えない)。
  まだ受信していない行は 0

どれも学習データの標準偏差で割る。起動直後 (先頭 `baseline_n` サンプル) は
ロボットが止まっていて段差に接触していない前提。

## ファイル構成

| ファイル | 内容 |
|---|---|
| `train.py` | 学習 |
| `predict.py` | ckpt で推論・評価 |
| `compare.py` | 設定の比較 (交差検証) |
| `detection.py` | 接触検出としての評価 |
| `docs/` | 検討記録 (`report.tex`)。`python3 docs/make_figs.py` で図を作り、`docs/build.sh` で PDF にする |
| `tasks.py` | タスク (推定対象) の定義 |
| `dataset.py` | CSV の読み込み |
| `estimator.py` | 特徴量・モデル・ckpt・逐次推論 |
| `evaluate.py` | 評価指標・プロット |
| `train.bash` | 起動スクリプト |
