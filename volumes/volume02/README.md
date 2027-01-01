# Pythonで学ぶベイズ最適化と能動学習 第2巻

[robotorchan 対応の合同実習と実行手順](../../practice/)（2027年1月1日）

**ガウス過程と確率的モデリング ― 理論・推論・不確実性・モデル設計 ―**

第I〜X部、全48章と実習Notebook 28本を収録しています。確率的サロゲートの意思決定から、多変量正規、ベイズ推論、GP回帰、周辺尤度、数値計算を第I部で扱います。第II部では、正半定値性、基本カーネル、合成、スペクトル、非定常性を扱います。第III部では、最適化、MCMC、変分推論、疎なGP、構造化計算を扱います。強度データには、第1巻第4章に掲載した合成材料試験を使います。

| 内容 | 場所 |
|---|---|
| 編集原稿 | `manuscript/chapters/` の第1〜48章（Quarto） |
| 演習の解答、用語索引 | `manuscript/appendices/` |
| 本文と対応する実習 | `notebooks/` のN01〜N28 |
| 共通の計算、数値照合と図表生成 | `scripts/` |
| E01の設定と結果 | `experiments/e01-settings.json`、`experiments/e01-results.json` |
| E02の設定と結果 | `experiments/e02-settings.json`、`e02-trials.csv`、`e02-summary.csv`、`e02-rff.csv`、`e02-validation.json` |
| E03の設定と結果 | `experiments/e03-settings.json`、`e03-validation.json`、`e03-sparse-trials.csv`、`e03-sparse-summary.csv`、`e03-mcmc-chains.csv` |
| 文献 | `references/phase2.bib`、`references/part2.bib`、`references/part3.bib` |
| 検証記録 | `reports/phase2-verification.md`、`reports/phase3-verification.md`、`reports/phase4-verification.md` |
| 全巻PDF・HTML | 公開用ZIP。原稿からは `manuscript/_book/` に再組版できます |
| 引用・利用条件 | [引用方法](publication/CITATION.md)、[利用条件](publication/LICENSE.md) |

## 第I〜III部の実習の対応

- N01　[分布から次の測定を判断する](notebooks/N01_probability_and_decisions.ipynb)（第1〜3章）
- N02　[GP回帰と複数候補の同時予測](notebooks/N02_gaussian_process_regression.ipynb)（第4章）
- N03　[周辺尤度で学習し、数値誤差を測る](notebooks/N03_learning_and_numerics.ipynb)（第5〜6章）
- N04　[基本カーネルのGram行列と事前軌跡](notebooks/N04_kernel_basics.ipynb)（第7〜8章）
- N05　[加法・交互作用・周期・スペクトル](notebooks/N05_composite_and_spectral.ipynb)（第9〜10章）
- N06　[変化点・変化区間・局所長さ尺度](notebooks/N06_nonstationary_kernels.ipynb)（第11章）
- N07　[複数初期値の学習と、長さ尺度を積分したGP予測](notebooks/N07_optimization_and_mcmc.ipynb)（第12〜13章）
- N08　[ELBO、誘導点、ミニバッチ学習](notebooks/N08_variational_and_sparse_gp.ipynb)（第14〜15章）
- N09　[格子・反復法・対数行列式](notebooks/N09_structured_gp.ipynb)（第16章）

## 第I〜III部を再現する

Linux x86_64でPython 3.12.16、PyTorch 2.9.1 CPU、Quarto 1.8.27、TeX Live 2026のXeLaTeXを使用しました。図にはNoto Sans CJK JPを使います。本文のPDFにはNoto Serif CJK JP、Noto Sans CJK JP、Noto Serif、Noto Sans、Noto Sans Mono CJK JP、DejaVu Sans Monoが必要です。

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cpu "torch==2.9.1+cpu"
python -m pip install -r environment/requirements-phase2.txt

export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export MPLBACKEND=Agg
python scripts/verify_phase2.py --check-book
python scripts/verify_phase3.py --check-book
python scripts/verify_phase4.py --check-book
python scripts/run_notebooks.py --part 1 --in-process
python scripts/run_notebooks.py --part 2 --in-process
python scripts/run_notebooks.py --part 3 --in-process
```

Notebook実行スクリプトは、実行したセルの出力をNotebookに保存します。第III部だけを実行する場合は `--part 3` を指定します。通常のJupyter環境では `--in-process` なしでも起動できます。JupyterLab等から開く場合は、上の仮想環境をカーネルに設定し、先頭から実行します。WindowsではPython仮想環境をPowerShellの `.venv\Scripts\Activate.ps1` で有効にします。時刻、絶対パス、実行時間は環境により変わります。

QuartoとXeLaTeXが見つかる環境で次を実行します。TeXにはKOMA-Scriptの `scrbook` 、`xeCJK`、`xurl`、`needspace` が必要です。出力は `manuscript/_book/` の `index.html` と `volume02.pdf` です。配布済みの本文図・数値表も同梱されているため、組版だけならPythonの事前実行は不要です。HTMLの数式表示にはMathJaxの読み込みが必要です。

```bash
quarto render manuscript
```

## データと文献

第I〜III部の温度・強度の例には学習用の合成データを使います。六件の入力と観測値、および二点の検算値は第1巻v1.0.1の教材ZIPの第4章から取得しました。数値と出典を `scripts/examples.py` に記録しています。第II部の比較は、仮定を検証できるように生成した無次元の信号です。条件と観測の乱数を `experiments/e02-settings.json` と `scripts/kernel_experiments.py` で確認できます。第III部のE03は、最適化とMCMCの合成材料例、疎なGPの固定条件比較、構造化計算の各照合を含みます。固定カーネルの保留被覆率と厳密GPへの近似精度を別々に記録しています。書誌と引用は、組版結果の巻末とBibTeXファイルを参照してください。

- 第1巻の公開HTMLと教材。[第1巻](https://tanakakao.github.io/bo-al-book/)
- 第1巻の利用条件。[LICENSE.md](https://github.com/tanakakao/bo-al-book/blob/gh-pages/LICENSE.md)
- 固定条件の参照実装。[GPyTorchモデル](https://docs.gpytorch.ai/en/stable/models.html)・[BoTorch公開モデル](https://botorch.org/docs/models)

## 第IV部　観測モデルと不確実性

第17〜21章、Notebook N10〜N12、合成実験E04を収録します。N10では反復からの分散推定とStudent-t尤度の双峰事後、N11では不確かな訓練入力と外挿・反復配分、N12では確率スコアとsplit conformal予測の被覆率を検証します。データ取得は不要です。

~~~bash
python scripts/verify_phase5.py --check-book
python scripts/run_notebooks.py --part 4 --in-process
python scripts/render_part04.py preview
~~~

## 第V部　構造化入力

第22〜26章を独立したPDF・HTMLで読めます。通し組版では第IV部に続きます。

| 読む・再現する内容 | 場所 |
|---|---|
| 編集原稿 | manuscript/chapters/22〜26のQMD |
| 第V部の目次・参考文献・演習 | manuscript/part05.qmd、references/part5.bib、manuscript/appendices/part05-answers.qmd |
| N13 混合・組成・高次元 | notebooks/N13_mixed_composition_high_dimension.ipynb |
| N14 線形次元削減・Corn NIR | notebooks/N14_linear_reduction_corn.ipynb |
| N15 疎な事前・潜在表現 | notebooks/N15_sparse_prior_and_latent_inputs.ipynb |
| E05の条件・試行・集計 | experiments/e05-settings.json、e05-trials.csv、e05-summary.csv、e05-verification.json |
| 第V部の試し組み | preview/part05.html、preview/part05.pdf |
| 検証報告 | reports/phase6-verification.md |

### 再現する

第V部で追加するPython依存はscikit-learnです。既存のPython環境では、次のコマンドで管理できます。

~~~bash
python -m pip install -r environment/requirements-phase6.txt
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export MPLBACKEND=Agg

python scripts/fetch_corn.py data/corn.mat
python scripts/verify_phase6.py --corn data/corn.mat --check-book
export VOLUME02_CORN_MAT="$PWD/data/corn.mat"
python scripts/run_notebooks.py --part 5 --in-process
python scripts/render_part05.py preview
~~~

第V部のPDFにはQuarto 1.8.27、XeLaTeX、KOMA-Script、xeCJK、xurl、needspace、および本巻の日本語フォントが必要です。HTMLの数式の表示にMathJaxを使います。ネット接続がない環境では、PDFで数式を読めます。

### Corn NIRの出典と利用範囲

配布元のCorn NIRファイルから、M5分光器の80行・700波長とプロパティ表の水分列を使います。波長は1,100〜2,498 nm、2 nm刻みです。データの尺度は配布ファイルに従います。原本のSHA-256をscripts/fetch_corn.pyと実験JSONに記録しています。配布元から取得した原データで再現してください。元ファイルの再配布条件を確認できていないため、配布ZIPには試行ごとの集計を収録しています。原本がない場合、検証スクリプトとN14は集計を読み込みます。再実行のJSONには原本から計算したか記録されます。 [Eigenvector Research Corn Data Set](https://www.eigenvector.com/data/Corn/)

## 第VI部　複数出力・情報源

| 内容 | 場所 |
|---|---|
| 編集原稿 | manuscript/chapters/ の第27〜30章 |
| 章立て・解答・参考文献 | manuscript/part06.qmd、manuscript/appendices/part06-answers.qmd、references/part6.bib |
| N16　多出力とマルチタスク | notebooks/N16_multioutput_and_multitask.ipynb |
| N17　スペクトル出力と欠測 | notebooks/N17_structured_spectral_output.ipynb |
| N18　Multi-Fidelity回帰 | notebooks/N18_multi_fidelity_regression.ipynb |
| E06　実験設定・予測・数値照合 | experiments/e06-settings.json、e06-trials.csv、e06-summary.csv、e06-structure.csv、e06-verification.json |
| 第VI部のPDFとHTML | preview/part06.pdf、preview/part06.html |
| 実施・検証報告 | reports/phase7-verification.md |

第VI部のデータは全て合成で、取得処理は不要です。Python環境は第V部と同じです。BoTorch 0.18.1の例では、整列した出力、長形式、欠測マスク、忠実度列に対して別々の公開クラスを使います。BoTorch例はNumPy/SciPyの固定条件の比較実験と測定目的が異なります。QuartoとXeLaTeX、および第V部で示した組版パッケージを使います。

~~~bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export MPLBACKEND=Agg
python scripts/verify_phase7.py --check-book --check-api
python scripts/run_notebooks.py --part 6 --in-process
python scripts/render_part06.py preview
~~~

前章までの共通実行手順と別に、第VI部の再現環境では観測ノイズの分散、配列の形状、CGの許容値を実習セル内に記録しています。HTMLの閲覧には展開したフォルダ構成を保ってください。

## 第VII部　非ガウス観測と分類

| 内容 | 場所 |
|---|---|
| 編集原稿 | manuscript/chapters/ の第31〜36章 |
| 章立て・解答・参考文献 | manuscript/part07.qmd、manuscript/appendices/part07-answers.qmd、references/part7.bib |
| N19　非共役推論と二値GP | notebooks/N19_nonconjugate_and_binary_gp.ipynb |
| N20　多クラス分類・順序回帰 | notebooks/N20_multiclass_and_ordinal_gp.ipynb |
| N21　観測モデルとモデル設計 | notebooks/N21_observation_models_and_design.ipynb |
| E07　実験設定・試行結果・数値検算 | experiments/e07-settings.json、e07-*.csv、e07-verification.json |
| 第VII部のPDFとHTML | preview/part07.pdf、preview/part07.html |
| 実施・検証報告 | reports/phase8-verification.md |

第VII部の学習・評価データはすべて合成で、取得処理は不要です。Pythonの依存は第V・VI部と共通です。固定カーネルの密な参照実装はNumPy/SciPy、誘導点を使う分類実習はGPyTorchの公開APIで実行します。各試行で学習、温度の適合、最終評価を別分割にしています。試行の実行時間はCPUなどの条件で変わります。実習のコードと結果の照合には、E07の検証JSONを参照してください。

~~~bash
python -m pip install -r environment/requirements-phase6.txt
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export MPLBACKEND=Agg
python scripts/verify_phase8.py --check-book --check-api
python scripts/run_notebooks.py --part 7 --in-process
python scripts/render_part07.py preview
~~~

PDF組版にはQuartoとXeLaTeX、第V部で示したTeXパッケージおよびフォントを使います。同梱HTMLを開くときは、展開したフォルダ構成を保ってください。

## 第VIII部　発展的な確率モデル

| 内容 | 場所 |
|---|---|
| 第37〜40章の原稿と組版入口 | manuscript/chapters/、manuscript/part08.qmd |
| 演習の解答・参考文献 | manuscript/appendices/part08-answers.qmd、references/part8.bib |
| N22　DKLとDeep GP | notebooks/N22_deep_kernel_and_deep_gp.ipynb |
| N23　有限幅BNN、NNGP、非GP対照 | notebooks/N23_neural_priors_and_non_gp_surrogates.ipynb |
| E08　学習件数・外挿・感度の比較 | experiments/e08-settings.json、e08-*.csv、e08-verification.json |
| 第VIII部のPDF・HTML | preview/part08.pdf、preview/part08.html |
| 実施・検証報告 | reports/phase9-verification.md |

合成データを使用します。CPU用PyTorchと第V〜VII部と同じPython環境で実行できます。計測時間はCPUや負荷で変動します。分位点だけを返す方式は密度を要する指標の欄を空欄にします。

~~~bash
python -m pip install -r environment/requirements-phase6.txt
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export MPLBACKEND=Agg
python scripts/verify_phase9.py --check-book
python scripts/run_notebooks.py --part 8 --in-process
python scripts/render_part08.py preview
~~~

組版にはQuartoとXeLaTeX、日本語フォントに加え、KOMA-Script、xeCJK、xurl、needspace、captionを使用します。HTMLは同梱の素材と同じディレクトリ構成で開いてください。

## 第IX部　モデル評価・診断・選択

| 内容 | 場所 |
|---|---|
| 第41〜45章の編集原稿と組版入口 | manuscript/chapters/、manuscript/part09.qmd |
| 章末の解答と参考文献 | manuscript/appendices/part09-answers.qmd、references/part9.bib |
| N24　評価設計、校正、診断と選択 | notebooks/N24_evaluation_validation_and_diagnosis.ipynb |
| 設定、外側fold、試行結果、選択と確認 | experiments/eval10-settings.json、eval10-folds.json、eval10-*.csv、eval10-verification.json |
| PDF・HTML | preview/part09.pdf、preview/part09.html |
| 実施・検証報告 | reports/phase10-verification.md |

この部はデータのダウンロードを必要としません。192観測の合成ロット比較と、第VII部で定めた合成分類を使います。CPUのみで実行可能です。Python依存は第V〜VIII部と共通です。この部の新規計算で使う主要ライブラリはNumPy、SciPy、scikit-learn、Matplotlibです。

~~~bash
python -m pip install -r environment/requirements-phase6.txt
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export MPLBACKEND=Agg
python scripts/verify_phase10.py --check-book
python scripts/run_notebooks.py --part 9 --in-process
python scripts/render_part09.py preview
~~~

計測時間はマシン負荷や数値計算環境で変わります。シード1199はモデル選択データに入れず、選択後の確認にだけ用います。PDF組版にはQuarto、XeLaTeX、KOMA-Script、xeCJK、xurl、needspace、captionと本巻の日本語フォントを使います。

## 第X部　実践と意思決定

| 内容 | 場所 |
|---|---|
| 第46〜48章の編集原稿と組版入口 | manuscript/chapters/、manuscript/part10.qmd |
| 終章、演習解答・参照表と書誌 | manuscript/appendices/part10-*.qmd、references/part10.bib |
| N25　コンクリートの配合・材齢 | notebooks/N25_concrete_mixture_and_age.ipynb |
| N26　Cornの近赤外スペクトルと装置間比較 | notebooks/N26_corn_spectra_and_transfer.ipynb |
| N27　赤ワイン品質の順序回帰 | notebooks/N27_wine_quality_ordinal.ipynb |
| N28　予測分布からBO・ALの候補提案 | notebooks/N28_posterior_to_bo_and_al.ipynb |
| 実験設定、分割ID、スコア、観測履歴 | experiments/e09-*、experiments/e10-* |
| 第X部単体のPDF・HTML | preview/part10.pdf、preview/part10.html |
| 実施・検証報告 | reports/phase11-verification.md |

第46章は、[UCI Concrete Compressive Strength](https://doi.org/10.24432/C5PK67)、[Eigenvector Research Corn](https://eigenvector.com/resources/data-sets/)、[UCI Wine Quality](https://doi.org/10.24432/C56S3T)の実測を使用します。UCIの2データはCC BY 4.0です。データ原本は各配布元から取得し、公開ファイルのSHA-256を照合します。E09とN26はCornの試料別原測定値を出力せず、集計値を収録しています。第47〜48章の選択と更新は合成データを使用します。全Notebookの実行には第V部のCornと第X部のデータの取得条件がそれぞれ適用されます。

~~~bash
python -m pip install --index-url https://download.pytorch.org/whl/cpu "torch==2.9.1+cpu"
python -m pip install -r environment/requirements-phase11.txt
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export MPLBACKEND=Agg
python scripts/fetch_phase11_data.py data/phase11
python scripts/verify_phase11.py --data data/phase11 --check-book
python scripts/run_notebooks.py --part 10 --in-process
python scripts/render_part10.py preview
~~~

データを別ディレクトリに置く場合は、Notebook実行時に VOLUME02_PHASE11_DATA に絶対パスを指定します。図と実験集計は検証スクリプトで再生成します。同梱HTMLを開く際は、展開時のフォルダ構成を保ってください。

## 全巻を再現する

Python 3.12.16のCPU環境で検証しました。実験、本文掲載Python、実習は一時コピーで再実行するので、配布済みの原稿と結果は保存されます。実行ログと、計測時間・メモリ使用量を除いた数値照合の結果が指定したディレクトリに残ります。

~~~bash
python -m pip install --index-url https://download.pytorch.org/whl/cpu "torch==2.9.1+cpu"
python -m pip install -r environment/requirements-phase11.txt
python scripts/fetch_phase11_data.py data/phase11
python scripts/verify_phase12.py --data data/phase11 --logs replay
quarto render manuscript
~~~

N14を単独で動かす場合、VOLUME02_CORN_MAT に取得した corn.mat の絶対パスを指定します。N25〜N27は data/phase11 を既定とし、別の場所では VOLUME02_PHASE11_DATA にディレクトリの絶対パスを指定します。

通しのPDFとHTMLは別配布の公開用ZIPに収録しています。手元の原稿から組版したファイルは `manuscript/_book/` に出力されます。索引は `manuscript/appendices/index-entries.tsv` を編集して `python scripts/build_subject_index.py` を実行すると更新できます。全巻の技術査読は [Phase 13 技術査読報告書](reports/phase13-technical-review.md)、章別の確認事項は [章別記録](reports/phase13-chapter-review.csv) を参照してください。

第三者素材の利用条件と著作権表示は [第三者素材の利用条件](manuscript/about/third-party/index.html) にあります。

通しのウェブ版はMathML対応ブラウザで数式を表示します。同梱の分冊HTMLは外部のMathJaxを参照します。
