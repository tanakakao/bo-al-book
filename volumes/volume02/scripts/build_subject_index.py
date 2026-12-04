"""Update the linked subject index from the editorial list and anchored chapters."""
import csv
import re
from pathlib import Path
from unicodedata import combining, normalize

ROOT = Path(__file__).resolve().parents[1] / "manuscript"
APPENDICES = ROOT / "appendices"
HEADING = re.compile(r"^## (.*?)(?: \{#([^}]+)\})?$")


def chapters():
    return {
        int(file.name[:2]): file
        for file in sorted((ROOT / "chapters").glob("[0-9][0-9]-*.qmd"))
    }


def reading_key(row):
    reading = row["読み"]
    plain = "".join(char for char in normalize("NFD", reading) if not combining(char))
    return plain, reading


def render_index():
    paths = chapters()
    targets = {}
    buffers = {number: path.read_text().splitlines(keepends=True) for number, path in paths.items()}
    for number, lines in buffers.items():
        found = [(i, HEADING.fullmatch(line.rstrip("\n"))) for i, line in enumerate(lines)]
        targets[number] = [(i, m[1], m[2]) for i, m in found if m]

    pdf = {"欧文・略語": [], "和文": []}
    html = {"欧文・略語": [], "和文": []}
    with (APPENDICES / "index-entries.tsv").open(newline="") as file:
        rows = list(csv.DictReader(file, delimiter="\t"))
    for row in sorted(rows, key=reading_key):
        link_group = "欧文・略語" if row["読み"].isascii() else "和文"
        term = row["用語"]
        pdf_links, html_links = [], []
        for target in row["参照先"].split("|"):
            chapter, prefix = target.split(":", 1)
            number = int(chapter)
            matches = [
                (position, index, heading, anchor)
                for position, (index, heading, anchor) in enumerate(targets[number], 1)
                if heading.startswith(prefix)
            ]
            if len(matches) != 1:
                raise ValueError(f"{term}: {target} has {len(matches)} headings")
            position, index, heading, anchor = matches[0]
            if anchor is None:
                anchor = f"sec-index-{number:02d}-{position:02d}"
                buffers[number][index] = f"## {heading} {{#{anchor}}}\n"
            pdf_links.append(f"\\hyperref[{anchor}]{{\\pageref*{{{anchor}}}}}")
            html_links.append(f"[第{number}章 {number}.{position}](../chapters/{paths[number].stem}.qmd#{anchor})")
        pdf[link_group].append((term, "、".join(pdf_links)))
        html[link_group].append((term, "、".join(html_links)))

    lines = ["# 事項索引 {#sec-subject-index}", "",
             "欧文・略語はアルファベット順、和文は読み順に並べています。PDFのページ番号とHTMLの節番号から該当箇所へ移動できます。", ""]
    lines.extend(("~~~{=latex}", r"\begingroup\small", r"\renewcommand{\arraystretch}{1.02}", "~~~", ""))
    for name in pdf:
        lines.extend((f"## {name}", "", '::: {.content-visible when-format="pdf"}', "",
                      "| 用語 | ページ |", "|---|---|"))
        lines.extend(f"| {term} | {refs} |" for term, refs in pdf[name])
        lines.extend(("", ":::", "", '::: {.content-visible when-format="html"}', "",
                      "| 用語 | 章・節 |", "|---|---|"))
        lines.extend(f"| {term} | {refs} |" for term, refs in html[name])
        lines.extend(("", ":::", ""))
    lines.extend(("~~~{=latex}", r"\endgroup", "~~~", ""))
    for number, path in paths.items():
        path.write_text("".join(buffers[number]))
    (APPENDICES / "subject-index.qmd").write_text("\n".join(lines))
    print(f"{len(rows)} terms, {sum(row['参照先'].count('|') + 1 for row in rows)} linked locations")


if __name__ == "__main__":
    render_index()
