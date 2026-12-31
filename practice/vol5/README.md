# 第5巻　robotorchan 対応教材

2027年1月1日　実装 047f260cd6910b70917e6398c322eb52e1f768ae

Python 3.12、Git、Noto Sans CJK JP を用意し、このファイルのあるフォルダで実行してください。
Windows PowerShell では有効化の行を `.venv\Scripts\Activate.ps1` に置き換えます。

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.9.1
python -m pip install -r requirements.txt
python scripts/execute_phase14_notebooks.py --jobs 2 --tag local
```

N00 と実習44本を実行します。新しい出力は results/phase14/local/ に保存されます。第16章 N15 は robotorchan.optim から安全探索を呼び、第34章 N33 は型付きの探索空間で実行中の試行を復元します。N33 の保存表や N34 の外部試行など、配布済みの results/ 以下の記録は刊行時のものです。requirements-phase14.txt は旧版の再現用です。

JupyterLab で個別に開くには同じ環境に `python -m pip install jupyterlab` で追加し、`jupyter lab` を起動します。
刊行時の手順は README-original.md、利用条件は LICENSE.md を参照してください。
