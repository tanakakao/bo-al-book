# 第2巻 Phase 11 実施・検証報告書

2026年12月3日。確定目次の第X部「実践と意思決定」（第46〜48章）、終章、付録の制作記録です。

## 実施内容と完成した資料

| 成果物 | 内容 | 状態 |
|---|---|---|
| 第46章 実データによるモデリング | コンクリートの新規配合・後期材齢、Corn近赤外の装置間移行、赤ワインの6段階の順序回帰。出典、観測単位、前処理、対照、校正、限界を記載 | 執筆済み・実行確認済み |
| 第47章 確率モデルとベイズ最適化 | 潜在と観測の予測、ノイズのある共同ベースライン、q=1・2、制約と出力相関、入力摂動、提案から観測後の更新まで | 執筆済み・実行確認済み |
| 第48章 確率モデルと能動学習 | 回帰、二値、多クラス、順序、レベル集合での逐次ラベル取得。取得の目的と独立テストの指標を対応付け | 執筆済み・実行確認済み |
| 終章・付録 | モデル設計から次の実験へ、演習解答、線形代数・微分、確率と情報量、数値計算、テンソル形状、モデル・尤度・推論、評価指標、記号・用語、Notebook対応 | 執筆済み |
| N25〜N28 | 実データ3本とBO・ALの実習1本 | 実行確認済み |
| E09・E10 | 固定設定、分割または取得の履歴、試行・集計・検算結果、生成図表 | 実行確認済み |
| 第X部単体のPDF・HTML | 第46〜48章、終章、付録、参考文献 | 組版確認済み |

## 新規作成ファイルと更新ファイル

| 場所 | 新規作成ファイル |
|---|---|
| manuscript/ | part10.qmd、第46〜48章のqmd、appendices/part10-conclusion.qmd、appendices/part10-answers.qmd |
| references/ | part10.bib。データの出典、関連文献を含む10件 |
| notebooks/ | N25_concrete_mixture_and_age.ipynb、N26_corn_spectra_and_transfer.ipynb、N27_wine_quality_ordinal.ipynb、N28_posterior_to_bo_and_al.ipynb |
| scripts/ | fetch_phase11_data.py、phase11_data_cases.py、phase11_decisions.py、phase11_figures.py、verify_phase11.py、render_part10.py |
| experiments/ | E09・E10の設定2件、CSV 7件、分割JSON、phase11-verification.json |
| environment/ | requirements-phase11.txt |
| manuscript/generated/、manuscript/chapters/figures/ | 自動生成表5件、図7件のPDFとSVG |
| preview/、reports/ | 第X部のPDF・HTMLと組版用素材、本報告書 |

更新した既存ファイルはREADME.md、scripts/run_notebooks.py、scripts/standalone_part.pyの3件です。Phase 10の配布ZIPのその他448件をバイト単位で照合しました。新しい配布ZIPの番号付き原稿は43章、実習は25本です。

## データ、利用条件と既存資産

| E09のデータ | 出典・利用条件 | 今回確かめた範囲 |
|---|---|---|
| Concrete Compressive Strength | UCI、Yeh、公開はCC BY 4.0。 [データのDOI](https://doi.org/10.24432/C5PK67) | 1,030行、完全に一致する7成分で428配合群。新規配合の群分割と、56日以下を学習側にした材齢分割 |
| Corn NIR | Eigenvector Researchが配布。再配布ライセンスを確認できなかったため原本と試料別測定値を同梱せず、出典と実験の集計値を収録。 [配布元](https://eigenvector.com/resources/data-sets/) | 80試料、700波長。M5で学習・選択・校正し、同一の保留16試料でM5とMP6を比較 |
| Wine Quality | UCI、Cortezほか、公開はCC BY 4.0。 [データのDOI](https://doi.org/10.24432/C56S3T) | 赤ワイン1,599行、品質3〜8。11特徴の完全一致で1,359群。6等級の学習データ150件と重複群を除外したテスト |

配布元から3ファイルを新規ディレクトリに取得し、SHA-256を記録・再照合しました。照合値と取得URLは scripts/fetch_phase11_data.py と experiments/phase11-verification.json にあります。E10は既知の生成式による合成データです。E09の物理測定をBO・ALの逐次実験として再利用した結果ではありません。

robotorchanのmainをコミット c40bb3feaad5696f07cedec399e01c4db42a9cba で確認し、コンクリートの28日強度BO、赤ワインの3段階順序AL、別配布元のCornを用いた帯域選択・ALを参照先にしました。赤ワインの実習では元の6等級を保ち、コンクリートでは材齢外挿を追加し、Cornは同一試料の装置間比較を選びました。既存Notebookの評価結果は転載していません。 [確認した事例一覧](https://github.com/tanakakao/robotorchan/tree/c40bb3feaad5696f07cedec399e01c4db42a9cba/examples/notebooks/case_studies)

## 数式・コードの検証

- **観測予測と校正**　平均を固定した正規観測予測のNLPDから標準偏差の共通倍率を導出し、実装の倍率と範囲制限を確認。学習・選択・校正・評価は別に保存しました。分類の各出力確率が合計1になることを確認しました。
- **共同事後**　BoTorchの公開SingleTaskGPとNumPyの条件付き正規分布を照合しました。標本形状は (128, 2, 1)、観測分散の増分は2点とも0.0016、平均の最大絶対差は 5.62×10⁻⁸ です。二候補の潜在標本値が等しい場合、改善量が一候補の場合と一致しました。
- **依存構造**　目的・制約の二変量正規例では、相関0で共同MC推定値と周辺の積の差が0.004未満でした。相関の符号を変えると差の向きが変わりました。摂動平均の例では候補IDが5から3へ変わりました。
- **能動学習**　分類の予測エントロピーが等しい二例について、BALDが0.368 natと0になることを検算。近似事後上での取得であり、実際のテスト誤差減少とは別の量です。
- **実行条件**　Linux x86_64、Python 3.12.16、CPU版PyTorch 2.9.1、GPyTorch 1.15.2、BoTorch 0.18.1、NumPy 2.3.5、SciPy 1.17.0、scikit-learn 1.8.0、Matplotlib 3.10.8、xlrd 2.0.2。数値ライブラリは1スレッドで実行しました。本文コード4例、実習4本・21セル、図7件、表5件を確認しました。Jupyterが実行環境のネットワーク情報の検出時に警告を出しましたが、4本とも全セルが完走しました。

## 実験結果

| 条件 | 結果の例 | 読み方 |
|---|---|---|
| コンクリート、未知配合 | RMSE中央値はMatérn GP 6.308 MPa、Ridge 7.594 MPa | 7成分の一致による群分割。製造ロットの検証には別途IDが必要 |
| Corn、PLS | M5とMP6でRMSE中央値 0.040、1.808。校正後の名目90%区間の被覆中央値 0.938、0.000 | 同一保留試料で装置を変更。MP6のデータは選択・校正に使用せず |
| 赤ワイン | 校正後のRPS中央値は4方式が0.067〜0.068（小数第3位まで） | 順序を仮定する二方式の一貫した優位は観測されず。品質3と8の観測は少ない |
| BO、追加6観測 | 推奨リグレット中央値はGPの取得が0.008〜0.010、ランダムが0.223 | 49点の固定候補、共通初期4点、8シード。最良観測点の単純リグレットも別記 |
| AL、追加8観測 | 回帰CRPSは情報量方式0.118、ランダム0.163。多クラスBrierはEntropy 0.652、BALD 0.654、ランダム0.644 | タスク・取得方法を変えると順位が変わる。テスト集合と校正集合を候補プールから隔離 |

E09は6シード、分割24件、条件別の試行レコード168件、同梱した点別予測25,056件です。E10は8シード、BOの途中経過208件、ALの途中経過936件です。途中経過の行数は独立試行数ではありません。失敗と数値警告は実験ランナーの捕捉範囲で0件です。

PDF全21ページを目視し、見出し・数式・図表の配置と、選択した文字領域のはみ出しを点検しました。PDFのしおり7件と内部参照19件、HTMLのリンク・素材115件、文献10件を確認しました。

ZIPの展開先でE09・E10とNotebook 4本を再実行しました。設定・分割・検証JSONとCSVの11ファイル、集計表5件、PDF図7件の描画、Notebookの全コードセルの出力が一致しました。

## 発見した制約と次の作業

- Cornは配布MATファイルの対応する行を同一試料として比較します。ファイルに独立した試料IDは含まれていません。装置内で調整した区間を補正なしで別装置に適用すると強く過信しました。コンクリートと赤ワインでは、公開行から真のロットを復元できません。評価の利用範囲を本文に明記しました。
- Wineの学習集合は既知ラベルから希少等級を確保しています。全ラベル未知から150件を測る場合やクラス比が変わる場合は別評価が必要です。BO・ALの結果は固定候補と近似方式を使った比較です。
- 本段階で参照したrobotorchan資産は利用目的とデータ定義を調査したものです。今回、同リポジトリ側の実装修正が必要と判定した再現不具合はありません。
- 累積のPhase 10配布ZIPには、第IV部に当たる第17〜21章とN10〜N12が入っていません。全巻の横断検証までにPhase 5成果物の所在を照合して統合します。第X部の制作判定と全巻の連結・査読・公開判定は別です。
- 次のPhase 12では全Notebook、本文コード、実験および図表を横断検証します。第1巻とのデザイン統一、巻全体の索引、公開資料は後の編集工程で扱います。

## 再現手順

配布ZIPを展開し、volumes/volume02 で実行します。CPU版PyTorchと依存の導入はREADMEの手順を参照してください。

~~~bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export MPLBACKEND=Agg
python scripts/fetch_phase11_data.py data/phase11
python scripts/verify_phase11.py --data data/phase11 --check-book
python scripts/run_notebooks.py --part 10 --in-process
python scripts/render_part10.py preview
~~~

環境変数 VOLUME02_PHASE11_DATA でデータの取得先を指定できます。組版はQuarto 1.8.27、TeX Live 2026のXeLaTeXとREADMEに示したフォントを使用しました。

**完了判定**　第X部・終章・付録の制作、実験と実習のCPUでの再現、PDF・HTMLの組版を完了しました。
