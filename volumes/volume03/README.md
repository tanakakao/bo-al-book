# 第3巻 公開候補版 rc3

[robotorchan 対応の合同実習と実行手順](../../practice/)（2027年1月1日）

全7部・24章、演習78問と解答、Notebook 23本を収録しています。第6〜9・17・19章を増補しました。

- 第7〜9章とN21で、第2巻第4章の観測六点から、潜在予測、共同標本、qEI・qNEI、独立したスクランブルによる候補順位の検証へ進みます。
- 第6章でGP-UCBの保証が使う仮定を実験設定に照らして読み、格子化による追加のリグレットを導きます。
- 第17章とN22で、基準フロント・参照点・制約の平滑化が、多目的バッチの順位に与える影響を切り分けます。
- 第19章とN23で、有限二候補に対するESとPESの二つの相互情報量の表現を検算し、観測ノイズによる候補の逆転を確かめます。

PDFはA4・11ptの73ページです。ウェブ版はQuarto Bookの章別35ページです。N01〜N23の全60コードセルをCPUの新規カーネルで再実行し、既存のCSVは前版と一致しました。

- ウェブ版の入口は `pages/volume03/index.html` です。
- `pages/volume03/volume03.pdf` と `pages/volume03/volume03-notebooks.zip` は配布用ファイルです。実習の手順と依存関係は教材ZIPのREADMEにあります。
- 章別原稿は `source/quarto-book/` にあります。Quarto 1.8.27で `quarto render source/quarto-book --to html` を実行できます。
- 統合原稿と図は `source/manuscript/` にあります。PDF組版に用いたスクリプトとCSSは `source/pdf-build/` にあります。
