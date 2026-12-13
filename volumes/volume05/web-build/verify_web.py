"""Verify coverage and local links in a generated Volume 5 web edition."""
import argparse
import base64
from collections import Counter
from pathlib import Path
import re
from urllib.parse import unquote, urlsplit

from lxml import html


def verify(site):
    files = sorted(site.glob("*.html"))
    expected = {"index.html", "preface.html", "references.html",
                *(f"chapter-{n:02}.html" for n in range(1, 37)),
                *(f"appendix-{n}.html" for n in "abcdef")}
    assert {f.name for f in files} == expected
    books = {f.name: html.parse(f).getroot() for f in files}
    anchors = {}
    kinds = Counter()
    internal_count = 0
    permitted_parent_assets = {"../", "../../", "../LICENSE.md",
                               "../BO_AL_book_vol5_v1.0.0.pdf",
                               "../BO_AL_book_vol5_v1.0.0_materials.zip"}
    for filename, doc in books.items():
        assert doc.get("lang") == "ja" and len(doc.xpath("//main[@id='content']/h1")) == 1, filename
        ids = [n.get("id") for n in doc.xpath("//*[@id]")]
        assert len(ids) == len(set(ids)), (filename, [i for i, n in Counter(ids).items() if n > 1])
        anchors[filename] = set(ids)
        for prefix in ("eq-", "ref-", "tab-", "fig-"):
            kinds[prefix] += sum(x.startswith(prefix) for x in ids)
        kinds["math"] += len(doc.xpath("//*[contains(concat(' ', normalize-space(@class), ' '), ' katex ')]"))
        for img in doc.iter("img"):
            scheme, raw = img.get("src", "").split(",", 1)
            assert scheme == "data:image/webp;base64" and img.get("alt"), filename
            data = base64.b64decode(raw, validate=True)
            assert data[:4] == b"RIFF" and data[8:12] == b"WEBP", filename
            kinds["images"] += 1
        for style in doc.xpath("//link[@rel='stylesheet']"):
            assert (site / style.get("href")).is_file()
        assert not doc.xpath("//script"), filename
        assert not doc.xpath("//*[contains(@class,'katex-error')]"), filename
    for filename, doc in books.items():
        for node in doc.xpath("//a[@href]"):
            href = node.get("href")
            url = urlsplit(href)
            if url.scheme or url.netloc or href in permitted_parent_assets:
                continue
            target = url.path or filename
            assert target in anchors, (filename, href)
            assert not url.fragment or unquote(url.fragment) in anchors[target], (filename, href)
            internal_count += 1
    style_css = (site / "math.css").read_text()
    font_paths = set(re.findall(r"url\((fonts/[^()]+\.woff2)\)", style_css))
    assert font_paths and all((site / p).read_bytes()[:4] == b"wOF2" for p in font_paths)
    assert kinds["ref-"] == 70 and kinds["eq-"] == 279 and kinds["tab-"] == 51, kinds
    assert kinds["images"] == kinds["fig-"] == 96, kinds
    assert kinds["math"] >= kinds["eq-"]
    return {"pages": len(books), "links": internal_count, **kinds}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("site", type=Path)
    args = parser.parse_args()
    print(verify(args.site))
