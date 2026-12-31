"""Rebuild the companion archives from an unchanged gh-pages checkout."""
import argparse
import hashlib
import json
import re
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

HERE = Path(__file__).resolve().parent
SOURCES = {
    1: ("downloads/BO_AL_book_vol1_materials.zip",
        "6f0026258f180005d8a1dde389f8f8b88e2824e2ba8294af27b28b4e3153a382"),
    5: ("volume05/BO_AL_book_vol5_v1.0.0_materials.zip",
        "e998bd5674469d47cddb8fc40973f944b8afee527d7fa3e4a4adc3fca235b8ed"),
}
# Chapter, insertion point (index of the following cell), explanation and runnable check.
ADDITIONS = {
    "04": (2, "初期データとモデル内部の値",
           "raw_train_Y は構築時に渡した強度です。標準化した内部の目的値と区別します。"
           "追加観測後の試行履歴は別に保存してください。",
           """torch.testing.assert_close(model.raw_train_X, train_x)
torch.testing.assert_close(model.raw_train_Y, train_y)
torch.testing.assert_close(model.raw_train_Yvar, train_yvar)
assert model.supports_fit and model.supports_mll"""),
    "06": (6, "完了試行を番号で照合する",
           "測定結果が戻る順番と提案順が違う場合にも、発行済みの番号で照合できます。",
           """for completed_trial in done:
    stored = study.get_trial(completed_trial.number)
    assert stored.state == TrialState.COMPLETE
    assert stored.value == completed_trial.value"""),
    "08": (6, "第4巻第6章への接続　74 MPa の境界を探す",
           "実数値を観測できるときは、事後平均が規格値に近く、かつ不確かさの大きい点を探せます。"
           "次節で測定する合否ラベルと区別してください。",
           """from robotorchan.acquisition import qStraddle

with torch.no_grad():
    boundary = qStraddle(reg_model, target=74.0, beta=1.96)(reg_pool)
    reference = 1.96 * latent_variance.sqrt() - (latent_mean - 74.0).abs()
    torch.testing.assert_close(boundary, reference)
print(f"境界探索 {140 + 40 * reg_pool[boundary.argmax()].item():.1f} °C")"""),
    "10": (6, "保持時間を固定して温度の効果を比べる",
           "保持時間は連続変数です。group_values に比較したい分数を渡します。"
           "固定した時間に観測がない場合にも、予測曲線は描けます。",
           """from robotorchan.visualization import plot_posterior

ax = plot_posterior(
    diagnostic_model, dimension=0, group_by=1, group_values=[15., 25., 35.],
    x_range=(140., 180.), resolution=81,
    style={"xlabel": "Temperature (°C)", "ylabel": "Strength (MPa)"},
)
assert len(ax.lines) >= 3
plt.show()"""),
}


def supplement(raw, chapter):
    nb = json.loads(raw)
    index, title, text, code = ADDITIONS[chapter]
    cells = [
        dict(cell_type="markdown", id="api-note-" + chapter, metadata={},
             source=["### " + title + "\n", "\n", text]),
        dict(cell_type="code", id="api-check-" + chapter, metadata={},
             execution_count=None, outputs=[], source=code.splitlines(keepends=True)),
    ]
    nb["cells"][index:index] = cells
    return (json.dumps(nb, indent=1, ensure_ascii=False) + "\n").encode()


def collect_results(files, run):
    """Only publish outputs produced by the exact chapter sources being packaged."""
    for name, data in files.items():
        if name.endswith((".csv", ".json")):
            files[name] = (run / name).read_bytes()
        if not name.endswith(".ipynb"):
            continue
        nb = json.loads((run / name).read_bytes())
        source = json.loads(data)
        for cell, expected in zip(nb["cells"], source["cells"], strict=True):
            if cell["cell_type"] != expected["cell_type"] or cell["source"] != expected["source"]:
                raise ValueError(f"Source mismatch: {name}")
            if cell["cell_type"] != "code":
                continue
            if cell["execution_count"] is None:
                raise ValueError(f"Unexecuted cell: {name}")
            for output in cell["outputs"]:
                if output["output_type"] == "error":
                    raise ValueError(f"Execution failed: {name}")
                if output.get("name") == "stderr":
                    output["text"] = [
                        re.sub(r"^.*[/\\]([^/\\]+[.]py:\d+: )", r"\1", line)
                        for line in output["text"]
                    ]
        files[name] = (json.dumps(nb, ensure_ascii=False, indent=1) + "\n").encode()


def build(pages, destination, volume, executed=None):
    name, expected = SOURCES[volume]
    source = pages / name
    if hashlib.sha256(source.read_bytes()).hexdigest() != expected:
        raise ValueError(f"Unexpected edition: {source}")
    with ZipFile(source) as archive:
        files = {p.removeprefix("BO_AL_book_vol1_materials/"): archive.read(p)
                 for p in archive.namelist() if not p.endswith("/")}
    files["README-original.md"] = files.pop("README.md")
    if volume == 1:
        files["requirements-original.txt"] = files.pop("requirements.txt")
        for chapter in ADDITIONS:
            path, = [p for p in files if p.startswith(f"notebooks/ch{chapter}_")]
            files[path] = supplement(files[path], chapter)
        if executed:
            collect_results(files, executed)
    files["requirements.txt"] = (HERE / "requirements.txt").read_bytes()
    overlay = HERE / f"vol{volume}"
    for path in overlay.rglob("*"):
        if path.is_file() and path.suffix in {".md", ".py", ".ipynb"}:
            rel = path.relative_to(overlay).as_posix()
            if rel != "README.md" and rel not in files:
                raise ValueError(f"Unmatched source: {rel}")
            files[rel] = path.read_bytes()
    if volume == 1 and executed:
        files["README.md"] = files["README.md"].decode().replace(
            "保存済みの出力は刊行時のものです。", "保存済みの出力は更新教材を再実行した結果です。"
        ).encode()
    destination.mkdir(parents=True, exist_ok=True)
    stem = f"vol{volume}-047f260"
    with ZipFile(destination / (stem + ".zip"), "w") as archive:
        for path, data in sorted(files.items()):
            archive.writestr(ZipInfo(f"{stem}/{path}"), data, compress_type=ZIP_DEFLATED)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pages", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--executed-vol1", type=Path, help="Root of a completed Volume 1 run")
    args = parser.parse_args()
    for volume in SOURCES:
        build(args.pages, args.output, volume, args.executed_vol1)
