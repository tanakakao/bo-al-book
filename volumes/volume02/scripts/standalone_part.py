"""Render a standalone, numbered volume part with the shared Quarto layout."""
import re
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory


def render_part(part, output, chapters, bibliographies, experiment, extra_sources=()):
    root = Path(__file__).resolve().parents[1]
    manuscript = root / "manuscript"
    output = output.resolve()
    with TemporaryDirectory(prefix=f"volume02-{part}-") as name:
        stage = Path(name)
        working = stage / "manuscript"
        for sub in ("chapters/figures", "appendices", "generated"):
            (working / sub).mkdir(parents=True)
        (stage / "references").mkdir()
        for name in (part+".qmd", "preamble.tex", "book.css"):
            shutil.copy2(manuscript / name, working / name)
        for number in chapters:
            prefix=f"{number:02d}"
            paths=list(manuscript.glob(f"chapters/{prefix}-*.qmd"))
            if len(paths)!=1:
                raise ValueError(f"chapter {prefix} must identify exactly one source")
            paths += list(manuscript.glob(f"chapters/figures/ch{prefix}_*.pdf"))
            paths += list(manuscript.glob(f"chapters/figures/ch{prefix}_*.svg"))
            for path in paths:
                shutil.copy2(path, working / path.relative_to(manuscript))
        experiments = (experiment,) if isinstance(experiment, str) else experiment
        for name in experiments:
            for path in (manuscript / "generated").glob(f"{name}-*.qmd"):
                shutil.copy2(path, working / "generated" / path.name)
        answers = Path("appendices") / (part+"-answers.qmd")
        unnumbered = (answers, *extra_sources)
        for path in unnumbered:
            shutil.copy2(manuscript / path, working / path)
        for book in bibliographies:
            shutil.copy2(root/"references"/book, stage/"references"/book)
        shutil.copytree(working/"generated", stage/"generated")
        shutil.copytree(working/"chapters"/"figures", working/"figures")

        file = part+".qmd"
        subprocess.run(["quarto","render",file,"--to","html"],cwd=working,check=True)
        for path in (working / path for path in (Path(file), *unnumbered)):
            source=path.read_text(encoding="utf-8")
            # KOMA's unnumbered chapter command assigns the PDF bookmark at the heading.
            source=re.sub(r"^# (.+) \{\.unnumbered\}$",
                          lambda match:"\n~~~{=latex}\n\\addchap{"+match[1]+"}\n~~~\n",
                          source,flags=re.M)
            path.write_text(source,encoding="utf-8")
        subprocess.run(["quarto","render",file,"--to","pdf"],cwd=working,check=True)
        output.mkdir(exist_ok=True,parents=True)
        for name in (part+".html",part+".pdf","book.css"):
            shutil.copy2(working/name,output/name)
        for name in (part+"_files","figures"):
            if (working/name).is_dir():
                shutil.copytree(working/name,output/name,dirs_exist_ok=True,
                                ignore=shutil.ignore_patterns("*.pdf"))
