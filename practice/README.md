# 同じ六つの観測から、次に測る温度を選ぶ

『Pythonで学ぶベイズ最適化と能動学習』第1〜5巻の合同実習です。第1巻第4章の合成材料を使います。観測済みの6点を変えずに、目的を切り替えたときの提案を比べます。

[合同実習を開く](material.ipynb) ・ [検証した robotorchan のソース](https://github.com/tanakakao/robotorchan/tree/047f260cd6910b70917e6398c322eb52e1f768ae)

## なぜ同じデータから違う温度を選ぶのか

140〜180 °C を 1 °C 刻みに区切り、測定済みの条件を除きます。温度は 0〜1 に正規化し、強度は MPa で記録しました。観測誤差の標準偏差が 2 MPa なので、GP に渡す観測分散は 4 MPa² です。第2巻の固定カーネルの手計算と区別し、ここでは長さ尺度を学習します。

| 目的 | 選んだ温度 | 事後平均 | 潜在標準偏差 | 使用した獲得関数 |
|---|---:|---:|---:|---|
| 観測した最高強度を超えたい | 152 °C | 83.11 MPa | 1.88 MPa | LogExpectedImprovement |
| 予測が最も不確かな点を測りたい | 140 °C | 76.88 MPa | 2.76 MPa | qPosteriorVariance |
| 強度が 74 MPa になる境界を調べたい | 179 °C | 74.04 MPa | 2.05 MPa | qStraddle |

境界の得点は、標準偏差の 1.96 倍から平均と 74 の距離を引いた値です。140 °C では約 2.53、179 °C では約 3.98 です。後者は標準偏差が小さくても平均が境界に近いため選ばれます。強度を測れることが前提です。合否しか得られない場合は第1巻第8・9章の分類モデルに進みます。

第3巻第7・8章のように観測誤差を考慮し、基準となる潜在強度もサンプリングすると、同じ候補から qLogNoisyExpectedImprovement は 153 °C を選びました。512標本、乱数種2026の一例です。最終推薦や実測での優劣は、この一回の提案からは決まりません。

## 各巻の実習を読む

| 巻と章 | 対応する実装 | 読み取ること |
|---|---|---|
| 第1巻 第4・6・8・10章 | raw_train_Y、get_trial、qStraddle、plot_posterior | 元の単位、試行番号、予測断面を確認する |
| 第2巻 第4・46章 | SingleTaskGP、posterior | 潜在関数と次の測定値のばらつきを分ける |
| 第3巻 第4・7・8・23章 | LogEI、qLogNEI、多目的の事例 | 改善の基準と参照点の選び方を区別する |
| 第4巻 第2・3・6章 | qPosteriorVariance、qStraddle | 予測と境界判定の違いを検算する |
| 第5巻 第7・9・16・34章 | MixedSingleTaskGP、propose_safe_expansion、Study | 許容条件、安全性の判定、試行の復元を分ける |

第5巻の N15 では `from robotorchan.optim import propose_safe_expansion` を使います。有限候補をモデルの保守側の限界で絞るため、原著の SafeOpt の到達可能性の保証は引き継ぎません。N33 は `Continuous` と `Categorical` で列の意味を宣言し、提案中の試行を同じ番号で復元します。BoTorch を直接使う比較例では `fixed_features_list` を引き続き指定します。

## 次に試す実装

- 条件が時間とともに変わる場合は [81 時変目的の最適化](https://github.com/tanakakao/robotorchan/blob/047f260cd6910b70917e6398c322eb52e1f768ae/examples/notebooks/81_dynamic_bo.ipynb) で、測定時刻と操作変数を切り分けます。
- 物理式で平均応答を説明できる場合は [92 物理平均と残差 GP](https://github.com/tanakakao/robotorchan/blob/047f260cd6910b70917e6398c322eb52e1f768ae/examples/notebooks/92_physics_informed_foundation.ipynb) で、式に残る誤差を学びます。
- 入力のばらつきが気になる場合は [101 不確実性の伝播](https://github.com/tanakakao/robotorchan/blob/047f260cd6910b70917e6398c322eb52e1f768ae/examples/notebooks/101_uncertainty_quantification.ipynb)、[102 感度分析](https://github.com/tanakakao/robotorchan/blob/047f260cd6910b70917e6398c322eb52e1f768ae/examples/notebooks/102_sensitivity_analysis.ipynb)、[103 ロバスト BO と能動学習](https://github.com/tanakakao/robotorchan/blob/047f260cd6910b70917e6398c322eb52e1f768ae/examples/notebooks/103_uq_active_learning_robust_bo.ipynb) に進みます。
- 製品の仕様がスペクトルなら、[108 目標曲線への最適化](https://github.com/tanakakao/robotorchan/blob/047f260cd6910b70917e6398c322eb52e1f768ae/examples/notebooks/108_functional_target_bo.ipynb) で配合を、[110 部分観測の選択](https://github.com/tanakakao/robotorchan/blob/047f260cd6910b70917e6398c322eb52e1f768ae/examples/notebooks/110_functional_active_learning.ipynb) で次に測る周波数を選びます。
- 計測値から未知量を求める場合は [114 欠測を含む逆解析](https://github.com/tanakakao/robotorchan/blob/047f260cd6910b70917e6398c322eb52e1f768ae/examples/notebooks/114_inverse_gaussian.ipynb) と [115 次に計算する順モデルの条件](https://github.com/tanakakao/robotorchan/blob/047f260cd6910b70917e6398c322eb52e1f768ae/examples/notebooks/115_inverse_active.ipynb) で、推定したい量と追加計算の入力を区別します。

## 実行する

Linux、Python 3.12、PyTorch 2.9.1 CPU、BoTorch 0.18.1、GPyTorch 1.15.2 で確認しています。Git と日本語フォント Noto Sans CJK JP を用意し、リポジトリのルートから次を実行してください。Windows PowerShell の有効化は `.venv\Scripts\Activate.ps1` です。

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.9.1
python -m pip install -r practice/requirements.txt
python -m pip install jupyterlab
jupyter lab practice/material.ipynb
```

## 教材を再構築する

刊行時の PDF と配布物は当時の条件を記録しています。第1・5巻の更新用 ZIP は元の教材とこのディレクトリから作ります。第2〜4巻では従来の独立実装をそのまま使えます。

```bash
git fetch origin gh-pages
git worktree add --detach ../book-pages FETCH_HEAD
python practice/build.py ../book-pages ../materials
```

生成した各 ZIP を別々に展開し、各フォルダの README に従って実行します。初回に作る第1巻 ZIP には刊行時の保存出力が含まれます。第5巻の保存実験表も刊行時の記録です。再実行時は環境、乱数、数値最適化の収束により差が出ます。

第1巻を再実行した後、実行済みの教材フォルダを次のように指定すると、出力付きの更新版を作れます。配布時はこの手順で作った ZIP を使います。

```bash
python practice/build.py ../book-pages ../materials --executed-vol1 ../materials/vol1-047f260
```

## 実行記録　2027年1月1日

第1巻は12本・53コードセル、第5巻は環境確認を含む45本・248コードセル、合同実習は1本・5コードセルです。第1巻の補足4本は更新 ZIP から再実行しました。第5巻は付属の実行スクリプトで全件を確認しました。第2・3巻の参照先は実装のソースと照合しました。第2〜4巻の独立教材の再実行と、刊行時の大規模実験の再計算は対象外です。

第1巻第8章のラベル10件時の期待 Brier 損失は、20シードの中央値で、ランダム 0.1516、予測エントロピー 0.1438、BALD 0.1510 でした。刊行時の予測エントロピーは 0.1461 です。第9章の保留120件の Brier 損失は、初期8件で 0.2003、BALD で1件追加後は 0.1575 でした。更新前後では Python 環境も変わるため、差の原因をライブラリの変更だけに帰することはできません。

| 実習 | 実行時に確認した警告 | 結果を読む際の注意 |
|---|---|---|
| 第1巻 | 進捗表示用ウィジェットの不足、第9章の非連続テンソル | 表示・処理速度に関する警告です。 |
| 第5巻 N13 | 条件付け時のテンソル次元 | 入出力の軸と、測定しなかった出力の変化を確認してください。 |
| N16b・N24 | 行列分解時の対角項の追加 | 近い候補や重複候補では数値安定性を確認してください。 |
| N20a・N20b | EI 系の数値精度 | 転移の比較例です。通常の改善最大化では対数版も検討してください。 |
| N22 | SciPy による最適化の試行中に異常終了の警告 | セルは完走しました。個々の最適化試行の収束を保証するものではありません。 |
| N32a | 未標準化の出力 | 分類ラベルと連続応答で尺度の扱いを分けてください。 |
