# 第6巻　時系列・関数データのガウス過程と逐次意思決定

『Pythonで学ぶベイズ最適化と能動学習』／ tanakako ／ 第1版 公開候補 rc3 ／ 2027年1月1日

[ウェブ版](https://tanakakao.github.io/bo-al-book/volume06/web/) ・ [PDF](https://tanakakao.github.io/bo-al-book/volume06/BO_AL_book_vol6_rc3.pdf) ・ [実習教材](https://tanakakao.github.io/bo-al-book/volume06/BO_AL_book_vol6_rc3_materials.zip)

一回の運転の中で得られる温度曲線と、日を追って届く試験結果をどう区別するか。全11部36章で、予測の時点と実験の単位を決めるところから、次の操作と測定の選択までを扱う。各章は定義、仮定、定理・命題と証明から応用に進む。図、基本実習、比較実験と実験設計の注意点に加え、各章3問、全108問の演習と解答を収録した。付録Eは定義・命題索引。

| 部 | 章 | 読み始める実習 |
| --- | --- | --- |
| 1　時系列予測の基礎 | 1〜3 | [受領済みの結果を選ぶ](notebooks/N01.ipynb) |
| 2　時間カーネルと非定常性 | 4〜6 | [周期を指定する](notebooks/N04.ipynb) |
| 3　自己回帰と状態空間 | 7〜10 | [ラグを作る](notebooks/N07.ipynb) |
| 4　多出力・時空間 | 11〜13 | [別のセンサーを使う](notebooks/N11.ipynb) |
| 5　オンライン学習・近似と検証 | 14〜16 | [古い観測を弱める](notebooks/N14.ipynb) |
| 6　動的ベイズ最適化 | 17〜20 | [動的リグレット](notebooks/N17.ipynb) ・ [逐次実験](notebooks/N19.ipynb) |
| 7　時系列の能動学習 | 21〜23 | [未来の分散削減](notebooks/N21.ipynb) |
| 8　関数データ解析 | 24〜26 | [不均一な格子](notebooks/N24.ipynb) |
| 9　関数入出力GP | 27〜30 | [温度履歴を入力する](notebooks/N27.ipynb) |
| 10　関数の最適化と能動学習 | 31〜34 | [目標曲線](notebooks/N31.ipynb) ・ [部分計測](notebooks/N33.ipynb) |
| 11　実測演習 | 35〜36 | [年間予測](notebooks/N35.ipynb) ・ [半年分の復元](notebooks/N36.ipynb) |

## 実行

Python 3.12、Git、日本語フォント（Noto Sans CJK JP、游ゴシック、ヒラギノ角ゴのいずれかを推奨）を使用。新しい仮想環境を有効にしてこのディレクトリで実行する。依存先は [robotorchan 047f260](https://github.com/tanakakao/robotorchan/tree/047f260cd6910b70917e6398c322eb52e1f768ae) に固定した。検証には Linux と CPU 版 PyTorch を使った。

```sh
python -m pip install -r requirements.txt
python notebooks.py --test
```

Jupyter または VS Code から使う場合はこの環境のカーネルを選び、各ファイルを先頭から実行する。解答は末尾で展開できる。各実習は単独で実行できる。ノートの作業用コピーは別の場所に置く。

- `python notebooks.py` は原稿、共通処理、実習本体と参照値から全36本を再生成する。出力セルは保存しない。`--test` 付きではIPythonの名前空間を毎回リセットし、数値の一致と図の出力を検査する。判定の相対許容差は 1e-4、絶対許容差は 1e-7。最適化の結果は処理系に依存する。
- `python run.py 19 31` は第19・31章の図と基本実習の参照値を更新する。`python compare.py 19 31` で対応する比較表を更新する。引数なしで全章を上書きするため、比較前に元の results を保存する。
- 第1〜34章は合成例。第35・36章は [statsmodels の co2](https://www.statsmodels.org/stable/datasets/generated/co2.html) を読み込む。観測の原ファイルは同梱しない。第35章は年初の12か月予測、第36章は6月末時点の後半復元で、基本実習の誤差を直接比較できない。第36章の比較実験では使用できる記録をそろえ、3手法で同じ30か月を採点する。

## 編集・組版

[各部の導入と表](parts.txt)、[定義と証明・理論演習](theory.txt)、[応用原稿](chapters.md)、[追加の導出と演習](depth.txt)、[実験設計](design.txt)、[比較コード](comparisons.txt)、[参考文献](references.txt)、[共通処理](common.py)、[章別コード](examples.txt) が入力。原稿の見出し末尾は文献番号。章末の「>」「?」「!」は順に図の読み方、演習、解答例。実習の見出しには章番号、図題、横軸、縦軸、指標名を記載した。

別ディレクトリに同リポジトリの gh-pages ブランチを用意する。例ではそのルートを /path/to/pages とする。ウェブ版は第5巻の KaTeX スタイルとフォントを参照するため、両巻の相対パスを保つ。XeLaTeX（KOMA-Script、fontspec、unicode-math、needspace、booktabs、tabularx、fancyvrb、hyperref等）、Noto Serif CJK JP、Noto Sans CJK JP、DejaVu Sans Mono、Latin Modern Math と Node.js を用意する。ウェブ版は第5巻のスタイルシートと紹介ページのCSSを利用する。

```sh
python -m pip install playwright==1.62.0
python -m playwright install chromium
npm install --no-save --package-lock=false katex@0.16.22
python build.py /path/to/pages/volume06
python validate_web.py /path/to/pages/volume06
```

既存のChromiumを使う場合は環境変数 CHROMIUM に実行ファイルの絶対パスを指定する。ウェブの検査は内部リンク、図と画面幅を対象とする。組版ログは出力先の親ディレクトリの .typeset-vol6 に残る。ファイルの配布条件は [LICENSE.md](LICENSE.md) を参照。
