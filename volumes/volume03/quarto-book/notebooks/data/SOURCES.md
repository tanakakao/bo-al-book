# データの出典と加工

収録した三つのCSVは、下記データセットの一部を加工した教材用スナップショットです。元資料は各著者に帰属し、配布条件は [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) です。造形表のIDは元のパラメータセット番号です。

| ファイル | 出典・加工 |
|---|---|
| concrete_strength_28d.csv | I-Cheng Yeh (1998), Concrete Compressive Strength, DOI 10.24432/C5PK67。ZIP内の Concrete_Data.xls を読み、養生28日の425行を抽出。7成分が完全一致する配合の強度を算術平均し、417条件に集約。初出順にIDを振り、集約元件数を記録。 |
| concrete_slump.csv | I-Cheng Yeh (2007), Concrete Slump Test, DOI 10.24432/C5FG7D。ZIP内の slump_test.data の103行と元のIDを保持し、列名と行末を統一。 |
| titanium_lpbf.csv | Qixiang Luo, Yin Lu, Timothy W. Simpson, Allison M. Beese (2022), Processing, microstructure, mechanical property dataset for laser powder bed fusion additively manufactured Ti-6Al-4V, DOI 10.5281/zenodo.6587905。Ti-6Al-4V PSP feature table.xlsx の PSP linkage シートの行7〜48から、ID、出力、速度、最大引張強度、XCT測定の表面粗さの平均を抽出。両目的が数値で揃う35行を保持。 |

- [Concrete Compressive Strength](https://doi.org/10.24432/C5PK67) · [原ZIP](https://archive.ics.uci.edu/static/public/165/concrete+compressive+strength.zip)
- [Concrete Slump Test](https://doi.org/10.24432/C5FG7D) · [原ZIP](https://archive.ics.uci.edu/static/public/182/concrete+slump+test.zip)
- [Ti-6Al-4V LPBF dataset](https://zenodo.org/records/6587905) · [原Excel](https://zenodo.org/records/6587905/files/Ti-6Al-4V%20PSP%20feature%20table.xlsx?download=1)

| 取得した原ファイル | SHA-256 |
|---|---|
| concrete+compressive+strength.zip | dad85d14de8aee4e07479daa774e6b569a313715b71a3b92c95a07cf91c2c9a7 |
| concrete+slump+test.zip | 68d6a6813261bf8ecf79d8d7cc82b665bd5e9e6800c7705a16e671688c78e491 |
| Ti-6Al-4V PSP feature table.xlsx | 82d1ce6965246604eba5a7fa7314b7b4a8957863db1e7284ad5558e6d4ac8af9 |

加工を再現する場合は収録の `prepare_public_tables.py` を使います。既定のNotebookは加工済みCSVを直接読みます。原ファイルの再取得は不要です。

```bash
python -m pip install openpyxl==3.1.5 xlrd==2.0.1
python notebooks/data/prepare_public_tables.py strength.zip slump.zip titanium.xlsx notebooks/data
```

同じ原資料を用いる公開robotorchan事例との比較条件の差は、第23章4節に記載しています。 [公開事例集の照合元](https://github.com/tanakakao/robotorchan/blob/31cc12b562d6e5f0393035e42c562fbe12f032de/examples/notebooks/case_studies/README.md)
