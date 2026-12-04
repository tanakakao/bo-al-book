"""Run the complete Volume II numerical and notebook suite in a disposable copy."""
import argparse
import csv
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parents[1]
REPORTS = (
    "e01-results.json", "e02-validation.json", "e03-validation.json", "e04-verification.json",
    "e05-verification.json", "e06-verification.json", "e07-verification.json", "e08-verification.json",
    "eval10-verification.json", "phase11-verification.json",
)
TIMING = re.compile(
    r"(?:wall|time|dense|kron|iterative|model|fit|predict|fit_predict|select|solve|factor)_ms"
    r"(?:_(?:q1|median|q3|quartiles))?$"
)
MEMORY = {"peak_rss_mib", "baseline_peak_rss_mib"}


def stable_values(value):
    if isinstance(value, dict):
        return {k: stable_values(v) for k, v in value.items() if k not in MEMORY and not TIMING.fullmatch(k)}
    if isinstance(value, list):
        return [stable_values(v) for v in value]
    return value


def matches(a, b, allow_roundoff):
    if type(a) is not type(b):
        return False
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(matches(a[k], b[k], allow_roundoff) for k in a)
    if isinstance(a, list):
        return len(a) == len(b) and all(matches(x, y, allow_roundoff) for x, y in zip(a, b))
    if a == b:
        return True
    if allow_roundoff and isinstance(a, (str, float)):
        try:
            return math.isclose(float(a), float(b), rel_tol=1e-7, abs_tol=1e-9)
        except ValueError:
            return False
    return False


def read_result(path):
    if path.suffix == ".json":
        return json.loads(path.read_text(encoding="utf-8"))
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def compare_results(work):
    files = sorted(p for p in (ROOT / "experiments").iterdir() if p.suffix in (".csv", ".json"))
    groups = {"identical": [], "runtime_only": [], "roundoff": []}
    for original in files:
        actual = work / original.relative_to(ROOT)
        if original.read_bytes() == actual.read_bytes():
            key = "identical"
        else:
            baseline, replay = (stable_values(read_result(p)) for p in (original, actual))
            if matches(baseline, replay, False):
                key = "runtime_only"
            elif matches(baseline, replay, True):
                key = "roundoff"
            else:
                raise RuntimeError(f"Numerical mismatch: {original.name}")
        groups[key].append(original.name)
    return groups


def compare_notebooks(work):
    def cells(path):
        return [c for c in json.loads(path.read_text(encoding="utf-8"))["cells"]
                if c["cell_type"] == "code"]

    notebooks = sorted((work / "notebooks").glob("N*.ipynb"))
    assert [int(p.name[1:3]) for p in notebooks] == list(range(1, 29))
    counts, different = {}, []
    for path in notebooks:
        code = cells(path)
        saved = cells(ROOT / path.relative_to(work))
        assert [c["execution_count"] for c in code] == list(range(1, len(code)+1))
        assert all(o["output_type"] != "error" for c in code for o in c["outputs"])
        assert [c["source"] for c in code] == [c["source"] for c in saved]
        if [c["outputs"] for c in code] != [c["outputs"] for c in saved]:
            different.append(path.name)
        counts[path.name] = len(code)
    return counts, different


def run(work, logs, env, key, args):
    with (logs / f"{key}.log").open("w", encoding="utf-8") as stream:
        result = subprocess.run([sys.executable, *args], cwd=work, env=env,
                                stdout=stream, stderr=subprocess.STDOUT, check=False)
    if result.returncode:
        raise RuntimeError(f"{key} exited with {result.returncode}; see {key}.log")
    print(f"{key}: passed", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, type=Path, help="Directory from fetch_phase11_data.py")
    parser.add_argument("--logs", required=True, type=Path)
    args = parser.parse_args()
    data, logs = args.data.resolve(), args.logs.resolve()
    for name in ("corn.mat", "concrete.zip", "wine.zip"):
        if not (data / name).is_file():
            raise FileNotFoundError(data / name)
    logs.mkdir(parents=True, exist_ok=True)
    env = os.environ | dict(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
                            MPLBACKEND="Agg", PYDEVD_DISABLE_FILE_VALIDATION="1",
                            VOLUME02_PHASE11_DATA=str(data), VOLUME02_CORN_MAT=str(data/"corn.mat"),
                            CUDA_VISIBLE_DEVICES="")
    with TemporaryDirectory(prefix="volume02-replay-") as tmp:
        work = Path(tmp) / "volume02"
        shutil.copytree(ROOT, work, ignore=shutil.ignore_patterns(
            "preview", "reports", "data", "_book", ".quarto", "__pycache__"))
        figures = Path("manuscript/chapters/figures")
        for path in (work / figures).glob("ch*"):
            if path.suffix in (".pdf", ".svg"):
                path.unlink()
        for phase in range(2, 12):
            extra = {6: ["--corn", str(data/"corn.mat")], 7: ["--check-api"], 8: ["--check-api"],
                     11: ["--data", str(data)]}.get(phase, [])
            run(work, logs, env, f"phase{phase:02d}", [f"scripts/verify_phase{phase}.py", "--check-book", *extra])
        run(work, logs, env, "notebooks", ["scripts/run_notebooks.py", "--part", "all", "--in-process"])
        counts, different = compare_notebooks(work)
        chapters = sorted((work/"manuscript/chapters").glob("[0-9][0-9]-*.qmd"))
        snippets = {}
        for name in REPORTS:
            report = read_result(work/"experiments"/name)
            snippets.update(report.get("book_examples", report.get("examples", {})))
        assert sorted(snippets) == [p.name for p in chapters]
        built = {p.name for p in (work/figures).glob("ch*.pdf")}
        assert built == {p.name for p in (ROOT/figures).glob("ch*.pdf")}
        assert all((work/figures/Path(n).with_suffix(".svg")).is_file() for n in built)
        results = dict(
            python=sys.version.split()[0],
            packages={name: version(name) for name in (
                "numpy", "scipy", "scikit-learn", "matplotlib", "torch", "gpytorch",
                "botorch", "linear-operator", "xlrd", "nbformat", "nbclient", "ipykernel")},
            chapters=len(chapters), printed_examples=snippets, notebook_code_cells=counts,
            notebooks_with_output_changes=different, chapter_figures_rebuilt=len(built),
            comparisons=compare_results(work),
        )
    report = logs/"phase12-replay.json"
    report.write_text(json.dumps(results, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
