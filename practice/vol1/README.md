# 第1巻　robotorchan 対応教材

2027年1月1日　実装 047f260cd6910b70917e6398c322eb52e1f768ae

Python 3.12、Git、Noto Sans CJK JP を用意し、このファイルのあるフォルダで実行してください。
Windows PowerShell では有効化の行を `.venv\Scripts\Activate.ps1` に置き換えます。

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.9.1
python -m pip install -r requirements.txt
python notebooks/run.py
```

保存済みの出力は刊行時のものです。追加した第4・6・8・10章の補足セルを含め、第1巻の12本を順に再実行します。Notebook の出力、図、合成 CSV、数値記録を上書きするため、作業用のコピーで実行してください。第4章の六つの観測から第5章の改善と第8章の分散を比較するには、全巻合同実習も利用できます。

JupyterLab で個別に開くには同じ環境に `python -m pip install jupyterlab` で追加し、`jupyter lab` を起動します。
刊行時の手順は README-original.md、利用条件は LICENSE.md を参照してください。
