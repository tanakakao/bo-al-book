"""Build the complete Volume 5 web edition from the v1.0.0 source archive."""
import argparse
import base64
from collections import Counter
from html import escape
import importlib.util
import io
import json
from pathlib import Path
import re
import shutil
import subprocess

from lxml import html
from PIL import Image

HERE = Path(__file__).resolve().parent
BASE = "https://tanakakao.github.io/bo-al-book/volume05/web/"
TITLE = "第5巻 ベイズ最適化の発展理論と実装"
PARTS = [
    (1, "第I部　発展的ベイズ最適化の基礎"),
    (3, "第II部　高次元ベイズ最適化"),
    (7, "第III部　離散・カテゴリ・組合せ・混合ベイズ最適化"),
    (11, "第IV部　評価精度・評価費用・評価構造を考慮するベイズ最適化"),
    (16, "第V部　安全性・頑健性・不確実性を考慮するベイズ最適化"),
    (19, "第VI部　転移学習・過去の知識を利用するベイズ最適化"),
    (23, "第VII部　選好学習とベイズ最適化"),
    (26, "第VIII部　文脈依存ベイズ最適化"),
    (29, "第IX部　因果ベイズ最適化"),
    (33, "第X部　発展手法の統合と実践的なアルゴリズム設計"),
]
FIGURE = re.compile(
    r"^\\SeriesFigure\{\\includegraphics\[[^\n]*?\]\{(manuscript/figures/[^{}]+)\}\}"
    r"\{([^\n]+)\}$", re.M)
INPUT = re.compile(r"\\input\{manuscript/tables/([^}]+)\.tex\}")
TAG = re.compile(r"\\tag\{([A-F0-9]+\.\d+)\}")
REF = re.compile(r"式\s*[(（]\s*([A-F0-9]+\.\d+)\s*[)）]|(図|表)\s*([A-F0-9]+\.\d+)(?![0-9.])")
LABEL = re.compile(r"^(図|表)\s*([A-F0-9]+\.\d+)")


def convert_print_commands(text, source, assign_sections):
    def table(m):
        file = source / "manuscript" / "tables" / (m[1] + ".md")
        return file.read_text()
    text = INPUT.sub(table, text)
    text = FIGURE.sub(lambda m: f"![{m[2]}]({m[1]})", text)
    text = re.sub(r"(manuscript/figures/[^()\s]+)\.pdf(?=\))", r"\1.png", text)
    text = re.sub(r"(?m)^\\newpage\s*$", "", text)
    text = re.sub(r"\\texttt\{([^{}\n]+)\}", lambda m: "`" + m[1].replace(r"\_", "_") + "`", text)
    text = re.sub(r"(?m)^\*\*(表[0-9]+\.[0-9]+　[^\n]+?)\*\*(?=\n\n\|)", r": \1", text)
    text = re.sub(r"(?m)^(表[0-9]+\.[0-9]+　[^\n]+)$", r": \1", text)
    return assign_sections(text)


def visit(node):
    if isinstance(node, dict):
        if "t" in node:
            yield node
        for part in node.values():
            yield from visit(part)
    elif isinstance(node, list):
        for part in node:
            yield from visit(part)


def pandoc_json(source, markdown):
    return json.loads(subprocess.check_output(
        ["pandoc", "-f", "markdown+tex_math_dollars+raw_tex", "-t", "json",
         "--bibliography", str(source / "research/references.bib"),
         "--csl", str(source / "production/chicago-author-date-ja.csl"),
         "--metadata", "lang=ja", "--metadata", "link-citations=true", "--citeproc"],
        input=markdown, text=True, cwd=source))


def as_text(inlines):
    return "".join(
        x["c"] if x["t"] in {"Str", "Code"} and isinstance(x["c"], str)
        else " " if x["t"] in {"Space", "SoftBreak"} else ""
        for x in inlines)


def split_book(ast, filenames):
    chapters = []
    current = None
    for block in ast["blocks"]:
        if block["t"] == "Header" and block["c"][0] == 1:
            title = as_text(block["c"][2])
            current = {"title": title, "file": filenames[len(chapters)], "blocks": []}
            chapters.append(current)
        assert current is not None
        current["blocks"].append(block)
    assert len(chapters) == len(filenames)
    return chapters


def number_id(kind, number):
    return f"{kind}-{number.lower().replace('.', '-')}"


def attach_targets(chapters):
    targets, math = {}, {}
    for chapter in chapters:
        for node in visit(chapter["blocks"]):
            t = node["t"]
            c = node.get("c")
            if t == "Math":
                math.setdefault((c[0]["t"] == "DisplayMath", c[1]), None)
                if m := TAG.search(c[1]):
                    anchor = number_id("eq", m[1])
                    assert anchor not in targets, anchor
                    targets[anchor] = chapter["file"]
            if t not in {"Header", "Table", "Div", "Figure", "Span"}:
                continue
            attr = c[1] if t == "Header" else c[0]
            if t in {"Table", "Figure"}:
                strings = [x["c"] if x["t"] == "Str" else " " for x in visit(c[1])
                           if x["t"] in {"Str", "Space"}]
                if m := LABEL.match("".join(strings)):
                    attr[0] = number_id("fig" if m[1] == "図" else "tab", m[2])
            if anchor := attr[0]:
                if anchor in targets:
                    raise ValueError(f"Duplicate anchor: {anchor}")
                targets[anchor] = chapter["file"]
    return targets, math


def compile_math(math, katex):
    data = json.dumps(list(math), ensure_ascii=False)
    rendered = json.loads(subprocess.check_output(
        ["node", str(HERE / "render_math.cjs"), str(katex)], input=data,
        text=True))
    return dict(zip(math, rendered, strict=True))


def write_html(ast, blocks, source):
    payload = {**ast, "blocks": blocks,
               "meta": {k: v for k, v in ast["meta"].items() if k != "lang"}}
    return subprocess.check_output(
        ["pandoc", "-f", "json", "-t", "html5", "--highlight-style",
         str(source / "production/series-code.theme")],
        input=json.dumps(payload, ensure_ascii=False), text=True, cwd=source)


def resolve(anchor, filename, targets):
    target_page = targets[anchor]
    return ("" if target_page == filename else target_page) + "#" + anchor


def math_nodes(chapter, rendered):
    for n in visit(chapter["blocks"]):
        if n["t"] != "Math":
            continue
        mode, tex = n["c"]
        is_display = mode["t"] == "DisplayMath"
        css = "display" if is_display else "inline"
        tag = TAG.search(tex)
        attr = f' id="{number_id("eq", tag[1])}"' if tag else ""
        if is_display:
            label = f"式 {tag[1]}" if tag else "数式"
            attr += f' tabindex="0" role="group" aria-label="{label}"'
        n.update(t="RawInline", c=["html", f'<span class="math {css}"{attr}>'
                     f'{rendered[is_display, tex]}</span>'])


def local_images(doc, source, cached, figures):
    for img in doc.iter("img"):
        path = Path(img.get("src"))
        if path.is_absolute() or not path.as_posix().startswith("manuscript/figures/"):
            raise ValueError(f"Unexpected illustration: {path}")
        png = source / path.with_suffix(".png")
        if not png.exists():
            raise FileNotFoundError(png)
        if png not in cached:
            with Image.open(png) as im:
                with io.BytesIO() as buf:
                    im.save(buf, format="WEBP", lossless=True)
                    cached[png] = "data:image/webp;base64," + base64.b64encode(buf.getvalue()).decode()
            figures.add(path.name)
        img.set("src", cached[png])
        img.set("loading", "lazy")
        img.set("decoding", "async")


def cross_reference_prose(doc, filename, targets):
    for paragraph in doc.xpath('.//p[not(ancestor::figcaption) and not(ancestor::td) and not(ancestor::th) and not(ancestor::div[contains(@class,"csl-entry")])]'):
        for parent in [paragraph, *paragraph.xpath(".//strong | .//em")]:
            if parent.xpath("ancestor::a"):
                continue
            # Child tails are ordinary running text, even when that child is a link.
            for child in list(parent)[::-1] + [None]:
                text = parent.text if child is None else child.tail
                if text is None:
                    continue
                matches = []
                for m in REF.finditer(text):
                    kind = "eq" if m[1] else "fig" if m[2] == "図" else "tab"
                    ref = number_id(kind, m[1] or m[3])
                    if ref in targets:
                        matches.append((m, ref))
                if not matches:
                    continue
                if child is None:
                    parent.text = text[:matches[0][0].start()]
                    pos = 0
                else:
                    child.tail = text[:matches[0][0].start()]
                    pos = parent.index(child) + 1
                for i, (m, ref) in enumerate(matches):
                    companion = html.Element("a", href=resolve(ref, filename, targets))
                    companion.text = m[0]
                    end = matches[i + 1][0].start() if i + 1 < len(matches) else len(text)
                    companion.tail = text[m.end():end]
                    parent.insert(pos + i, companion)


def prepare_document(fragment, chapter, source, targets, cached, figures):
    doc = html.fragment_fromstring(fragment, create_parent="div")
    filename = chapter["file"]
    local_ids = {node.get("id") for node in doc.xpath(".//*[@id]")}
    for link in doc.iter("a"):
        address = link.get("href", "")
        if address.startswith("#") and address[1:] not in local_ids:
            link.set("href", resolve(address[1:], filename, targets))
    local_images(doc, source, cached, figures)
    cross_reference_prose(doc, filename, targets)
    for table in doc.iter("table"):
        wrapper = html.Element("div", {"class": "table-scroll", "tabindex": "0",
                                       "role": "region", "aria-label": "表"})
        table.getparent().replace(table, wrapper)
        wrapper.append(table)
    return doc


def entry(chapter, prefix=""):
    return f'<a href="{escape(chapter["file"], quote=True)}">{escape(prefix + chapter["title"])}</a>'


def shell(filename, title, body):
    is_index = filename == "index.html"
    description = "発展的なベイズ最適化の理論とPython実装を解説する日本語教科書。第5巻のウェブ版。"
    pagetitle = TITLE if is_index else f"{title} | 第5巻"
    canonical = BASE + ("" if is_index else filename)
    return f'''<!DOCTYPE html>
<html lang="ja">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="description" content="{description}">
<title>{escape(pagetitle)}</title>
<link rel="canonical" href="{canonical}">
<link rel="stylesheet" href="book.css">
<link rel="stylesheet" href="math.css">
</head>
<body>
<a class="skip" href="#content">本文へ移動</a>
<header class="site-header"><div class="inner">
<a class="book-name" href="index.html">{TITLE}</a>
<nav aria-label="共通ナビゲーション"><a href="index.html#toc">目次</a><a href="../BO_AL_book_vol5_v1.0.0.pdf">PDF</a><a href="../">教材・制作資料</a></nav>
</div></header>
<main id="content" class="content">{body}</main>
<footer class="site-footer">tanakako ／ 第1版 v1.0.0　<a href="../LICENSE.md">利用条件</a>　<a href="../../">シリーズ一覧</a></footer>
</body>
</html>'''


def chapter_html(doc, chapter, before, following):
    headings = [(h.get("id"), h.text_content()) for h in doc.xpath("./h2")]
    toc = ('<details class="chapter-toc" open><summary>このページの目次</summary><ul>' +
           "".join(f'<li><a href="#{escape(loc)}">{escape(title)}</a></li>' for loc, title in headings)
           + '</ul></details>') if headings else ""
    header = doc.xpath("./h1")[0]
    if toc:
        header.addnext(html.fragment_fromstring(toc))
    context = chapter.get("part")
    if context:
        header.addprevious(html.fragment_fromstring(f'<p class="section-context">{escape(context)}</p>'))
    prev = entry(before, "← 前へ　") if before else ""
    next_page = entry(following, "次へ　") if following else ""
    if next_page:
        next_page = next_page.replace("<a ", '<a class="next" rel="next" ', 1)
    inner = "".join(html.tostring(el, encoding="unicode") for el in doc)
    return shell(chapter["file"], chapter["title"], inner +
                 f'<nav class="chapter-nav" aria-label="前後のページ">{prev}{next_page}</nav>')


def toc_page(chapters):
    grouped = []
    by_file = {ch["file"]: ch for ch in chapters}
    for ix, (start, title) in enumerate(PARTS):
        end = PARTS[ix + 1][0] if ix + 1 < len(PARTS) else 37
        items = "".join("<li>" + entry(by_file[f"chapter-{i:02}.html"]) + "</li>" for i in range(start, end))
        grouped.append(f"<h3>{escape(title)}</h3><ul>{items}</ul>")
    last = "".join("<li>" + entry(ch) + "</li>" for ch in chapters[-7:])
    body = f'''<p class="edition">Pythonで学ぶベイズ最適化・能動学習</p>
<h1>{TITLE}</h1>
<p lang="en">Advanced Bayesian Optimization: Theory, Algorithms and Implementation</p>
<p>tanakako ／ 第1版 v1.0.0</p>
<p>高次元、混合変数、評価費用と忠実度、安全性、転移、選好、文脈、因果を扱う。各章では問題の定式化から理論の導出と実装へ進む。</p>
<div class="main-links"><a class="read-button" href="preface.html">はじめにを読む</a><a href="../BO_AL_book_vol5_v1.0.0_materials.zip">Python実習・再現データ（ZIP）</a></div>
<nav class="book-toc" aria-label="全巻の目次">
<h2 id="toc">目次</h2>
<p>{entry(chapters[0])}</p>{''.join(grouped)}
<h3>付録・参考文献</h3><ul>{last}</ul></nav>'''
    return shell("index.html", TITLE, body)


def math_styles(katex, output):
    css = (katex / "dist/katex.css").read_text()
    css = re.sub(
        r'(url\(fonts/[^()]+\.woff2\) format\("woff2"\))\s*,\s*'
        r'url\(fonts/[^()]+\.woff\) format\("woff"\)\s*,\s*'
        r'url\(fonts/[^()]+\.ttf\) format\("truetype"\)', r"\1", css)
    fonts = set(re.findall(r"url\(fonts/([^()]+\.woff2)\)", css))
    assert fonts and not re.search(r"url\(fonts/[^()]+\.(?:woff|ttf)\)", css)
    (output / "fonts").mkdir(exist_ok=True)
    for name in fonts:
        shutil.copyfile(katex / "dist/fonts" / name, output / "fonts" / name)
    (output / "math.css").write_text(css)


def build(source, output, katex):
    script = source / "scripts/generate_appendix_tables.py"
    spec = importlib.util.spec_from_file_location("volume5_table_assembly", script)
    assembly = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(assembly)
    manuscript = source / "manuscript"
    names = [manuscript / "phase17_front.md", *sorted((manuscript / "chapters").glob("ch*.md")),
             *sorted((manuscript / "appendices").glob("app_*.md"))]
    assert len(names) == 43
    merged = "\n\n".join(convert_print_commands(n.read_text(), source, assembly.section_links) for n in names)
    merged += "\n\n# 参考文献 {.unnumbered}\n\n::: {#refs}\n:::\n"
    ast = pandoc_json(source, merged)
    sections = ["preface.html", *[f"chapter-{n:02}.html" for n in range(1, 37)],
                *[f"appendix-{key}.html" for key in "abcdef"], "references.html"]
    chapters = split_book(ast, sections)
    for ix, (start, title) in enumerate(PARTS):
        end = PARTS[ix + 1][0] if ix + 1 < len(PARTS) else 37
        for n in range(start, end):
            chapters[n]["part"] = title
    if raw := [n for n in visit(ast["blocks"]) if n["t"] in {"RawInline", "RawBlock"}]:
        raise ValueError(f"Unconverted production commands: {raw[:12]}")
    targets, maths = attach_targets(chapters)
    rendered = compile_math(maths, katex)
    output.mkdir(parents=True, exist_ok=True)
    cached = {}
    figures = set()
    for i, chapter in enumerate(chapters):
        math_nodes(chapter, rendered)
        fragment = write_html(ast, chapter["blocks"], source)
        doc = prepare_document(fragment, chapter, source, targets, cached, figures)
        before = chapters[i - 1] if i else None
        following = chapters[i + 1] if i + 1 < len(chapters) else None
        (output / chapter["file"]).write_text(chapter_html(doc, chapter, before, following))
    (output / "index.html").write_text(toc_page(chapters))
    math_styles(katex, output)
    shutil.copyfile(katex / "LICENSE", output / "KaTeX-LICENSE.txt")
    shutil.copyfile(HERE / "book.css", output / "book.css")
    kinds = Counter(a.split("-", 1)[0] for a in targets)
    print(json.dumps({"reading_pages": len(chapters), "all_pages": len(chapters) + 1,
                      "images": len(figures), "equations_with_number": kinds["eq"],
                      "numbered_tables": kinds["tab"], "references": kinds["ref"],
                      "math_unique": len(maths)}, ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("katex", type=Path)
    args = parser.parse_args()
    build(args.source.resolve(), args.output.resolve(), args.katex.resolve())
