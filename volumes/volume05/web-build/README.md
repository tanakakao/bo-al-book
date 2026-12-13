# 第5巻ウェブ版の生成

第1版 v1.0.0（著者 tanakako）の本文制作ソースを入力とする。完成した公開版は [第5巻ウェブ版](https://tanakakao.github.io/bo-al-book/volume05/web/)。

Pandoc 3.1.11.1以上、Node.js、Python 3.12、lxml、Pillowを使用する。第5巻の公開ページから本文制作ソースZIPを取得して展開する。

```bash
python -m pip install lxml Pillow
mkdir -p vendor
npm pack katex@0.16.22 --pack-destination vendor
tar -xzf vendor/katex-0.16.22.tgz -C vendor
python build_web.py /path/to/edition-source out vendor/package
python verify_web.py out
```

生成したディレクトリをGitHub Pagesの `volume05/web/` に配置する。PDF・Python教材への相対リンクは `volume05/` の既存配布ファイルを参照する。KaTeXの利用条件は生成先の `KaTeX-LICENSE.txt` に同梱する。
