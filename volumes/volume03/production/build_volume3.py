from pathlib import Path
import os
import re
import shutil
import subprocess
import sys

source, output = map(lambda path: Path(path).resolve(), sys.argv[1:])
markdown = source / 'volume03-complete.md'
text = markdown.read_text()
notebook_table = text[text.index('| 章 | Notebook |'):text.index('## はじめに')].strip()
notebook_table = re.sub(r'\.\./notebooks/[^)]+', '#notebook-materials', notebook_table)
for chapter, ids in {8: 'N04、N06、N21', 9: 'N05、N06、N21'}.items():
    assert f'(#ch-{chapter})' in notebook_table and all(x in notebook_table for x in ids.split('、'))

body = text[text.index('## はじめに'):]
body = body.replace('2個。 **2.** $(20,-120)$。 **3.**',
                    '2個。\n\n**2.** $(20,-120)$。 **3.**')
body = re.sub(r'([_^])\\(mathcal|mathsf|mathrm|mathbf|mathbb) +([A-Za-z0-9])',
              r'\1{\\\2{\3}}', body)
body = re.sub(r'(?m)^---\n\n(?=## 第)', '', body)
body = re.sub(r'(?m)^## (第[IVX]+部 .+)$', r'# \1 {.unnumbered}', body)
body = re.sub(r'(?m)^## はじめに$', r'## はじめに {#preface .unnumbered}', body)
body = re.sub(r'(?m)^<a id="([^"]+)"></a>\n\n(#{2,3}) (.+)$',
              lambda m: f'{"##" if m[1].startswith("ch-") else m[2]} {m[3]} {{#{m[1]} .unnumbered}}', body)
body = re.sub(r'(?m)^#### (.+?)(?: \{(#[\w-]+)\})?$',
              lambda m: f"### {m[1]} {{{(m[2] + ' ') if m[2] else ''}.unnumbered .unlisted}}", body)
body = re.sub(r'(?m)^(### (?:本書の読み方|第\d+章))$', r'\1 {.unnumbered .unlisted}', body)
body = re.sub(r'(?m)^### (第\d+章) \{#(answer-\d+) \.unnumbered\}$', r'### \1 {#\2 .unnumbered .unlisted}', body)
body = re.sub(r'\.\./notebooks/[^)]+\.ipynb', '#notebook-materials', body)
body, captions = re.subn(
    r'(?m)^!\[(図\d+\.\d+) ([^\n]+)\]\((figures/[^)]+)\)\n\n\1　([^\n]+)$',
    r'![\1 \2。\4](\3){width=85%}', body)
assert captions == 20
body = re.sub(r'(?m)^## (第)(\d+)(章 )', r'## \1 \2 \3', body)
body = re.sub(r'(?m)^# (第)([IVX]+)(部 )', r'# \1 \2 \3', body)
body = body.replace('- 田中彬裕. 『Pythonで学ぶベイズ最適化と能動学習 第2巻', '- tanakakao. 『Pythonで学ぶベイズ最適化と能動学習 第2巻')
body += '''
## 実習対応・引用方法 {#notebook-materials .unnumbered}

実習番号 N01〜N23 は、配布教材 `volume03-notebooks.zip` 内の Notebook に対応します。実行環境と手順は教材の README にあります。

''' + notebook_table + '''

### 書籍の引用 {.unnumbered .unlisted}

tanakako（2026）『Pythonで学ぶベイズ最適化と能動学習 第3巻 ベイズ最適化の理論と実装』定義補訂版（v1.1.1）。参照箇所の章・節または Notebook 番号を添えてください。
'''
assert len(re.findall(r'^## 第 \d+ 章 ', body, re.M)) == 24
assert len(re.findall(r'^# 第 [IVX]+ 部 ', body, re.M)) == 7
assert len(re.findall(r'^!\[', body, re.M)) == 20
output.mkdir(parents=True, exist_ok=True)
shutil.copytree(source / 'figures', output / 'figures', dirs_exist_ok=True)
(output / 'volume03-print.md').write_text(body)
subprocess.run([
    'pandoc', 'volume03-print.md', '-f', 'markdown+tex_math_dollars',
    '--standalone', '--toc', '--toc-depth=2', '--top-level-division=part',
    '--metadata-file', str(Path(__file__).with_name('volume03-print.yml')),
    '--include-in-header', str(Path(__file__).with_name('volume03-header.tex')),
    '-o', 'volume03.tex',
], cwd=output, check=True)
tex = output / 'volume03.tex'
text = tex.read_text()
# The chapter headings carry the established Japanese labels.
text = re.sub(r'\\chapter\*\{([^}]+)\}\\label\{[^}]+\}\n\\addcontentsline\{toc\}\{chapter\}\{[^}]+\}', r'\g<0>\n\\markboth{\1}{\1}', text)
text = re.sub(
    r'\\part\*\{[^}]+\}\\label\{([^}]+)\}\n\\addcontentsline\{toc\}\{part\}\{([^}]+)\}\s*(.*?)\s*(?=\\chapter\*)',
    lambda match: '\\SeriesPart{' + match[1] + '}{' + match[2] + '}{\n' + match[3] + '\n}', text, flags=re.S)
text = re.sub(
    r'\\begin\{figure\}\n\\centering\n(\\includegraphics[^\n]+)\n\\caption\{([^}]+)\}\n\\end\{figure\}',
    lambda match: r'\SeriesFigure{' + match[1].replace(r'height=\textheight', r'height=.43\textheight,keepaspectratio') +
    '}{' + match[2] + '}', text)
text = text.replace(r'\begin{longtable}[]{@{}lllr@{}}' + '\n' + r'\toprule\noalign{}' + '\n採点条件',
                    r'\begin{longtable}[]{@{}p{.38\textwidth}p{.15\textwidth}p{.14\textwidth}p{.20\textwidth}@{}}'
                    + '\n' + r'\toprule\noalign{}' + '\n採点条件')
text = text.replace(r'\((7,0.2),(5,-0.2)\)、候補側が', r'\((7,0.2),(5,-0.2)\)、\allowbreak{}候補側が')
text = text.replace('EI\n  が0.9、独立の制約', 'EI が 0.9、独立の制約')
text = text.replace('0.8と0.5なら、制約付きEIはいくらですか。同時適合確率が実際には0.47と判明した場合も計算してください。',
                    '0.8 と 0.5 なら、制約付きEIはいくらですか。\\allowbreak{}同時適合確率が実際には 0.47 と判明した場合も計算してください。')
text = re.sub(r'(第 \d+ 章)\s+(?=[^\n])', r'\1\\quad{}', text)
if not subprocess.run(['kpsewhich', 'xeCJK.sty'], capture_output=True).stdout.strip():
    # Keep the same Latin and Japanese font families as the first volume even
    # when xeCJK is unavailable. The generated PDF strings remain plain text.
    text = re.sub(r'(?m)^ +\\(?:usepackage\{xeCJK\}|setCJK\w+font\[\]\{[^}]+\})\n', '', text)
    text = text.replace(r'\begin{document}', r'\begin{document}' + '\n' +
                        r'\XeTeXlinebreaklocale "ja"\XeTeXlinebreakskip=0pt plus .1pt')
    text = text.replace(r'\usepackage{needspace}',
                        r'\usepackage{needspace}' + '\n' +
                        r'\newfontfamily\SeriesJapaneseFont[Scale=1.043,ItalicFont={Noto Serif CJK JP}]{Noto Serif CJK JP}' + '\n' +
                        r'\DeclareRobustCommand{\SeriesCJK}[1]{{\SeriesJapaneseFont #1}}')
    preamble, document = text.split(r'\begin{document}', 1)
    japanese = re.compile(r'[\u3000-\u30ff\u3400-\u9fff\uf900-\ufaff\uff01-\uff60]+')
    def mixed_fonts(line):
        return japanese.sub(lambda run: r'\SeriesCJK{' + run[0] + '}', line)
    preamble = re.sub(r'(?m)^\\(?:title|subtitle)\{[^\n]+', lambda line: mixed_fonts(line[0]), preamble)
    preamble = preamble.replace(r'\hypersetup{',
                               r'\pdfstringdefDisableCommands{\def\SeriesCJK#1{#1}}' + '\n' + r'\hypersetup{')
    document = mixed_fonts(document)
    document = document.replace(r'\SeriesCJK{、}\hyperref', r'\SeriesCJK{、}\allowbreak{}\hyperref')
    document = re.sub(r' (\\textbf\{[2-6]\.\})', r' \\allowbreak{}\1', document)
    preamble = preamble.replace(r'\title{Python\SeriesCJK', r'\title{Python\hspace{5.2pt}\SeriesCJK')
    text = preamble + r'\begin{document}' + document
text = text.replace('Balandat, M. and Bakshy, E. (2020). Differentiable',
                    'Balandat, M. and Bakshy, E. (2020).\\newline Differentiable')
tex.write_text(text)
format_path = os.environ.get('BOOK_XELATEX_FORMAT')
xelatex = ['xelatex'] + (['-fmt', format_path] if format_path else [])
for run in range(3):
    with (output / f'xelatex-{run+1}.log').open('w') as log:
        subprocess.run(xelatex + ['-interaction=nonstopmode', '-halt-on-error', 'volume03.tex'],
                       cwd=output, stdout=log, stderr=subprocess.STDOUT, check=True)
