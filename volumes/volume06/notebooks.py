"""Create standalone chapter notebooks. Optional --test resets the IPython namespace per chapter."""
import json
import re
import sys
from IPython.core.interactiveshell import InteractiveShell
from IPython.utils.capture import capture_output
import nbformat as nb
from run import blocks, cells, root

def chapters():
    manuscript = (root / 'chapters.md').read_text(encoding='utf8')
    for section, x in zip(re.split(r'(?m)^# ',manuscript)[1:], blocks(), strict=True):
        header, *lines = section.strip().splitlines()
        title, refs = header.split(' | ')
        n, title = title.split(' ',1)
        assert n == x[0] and [s[:2] for s in lines[-3:]] == ['> ','? ','! ']
        yield n,title,refs,lines[:-3],*[s[2:] for s in lines[-3:]],x

def parts(x):
    pre, body, end = cells(x)
    imports, rest = pre.split('fig, ax =',1)
    creation, helpers = rest.split('def dist',1)
    return (imports+'\ndef dist'+helpers).strip(), 'fig, ax ='+creation+body+'\n'+end

def create(ch):
    n,title,refs,lines,caption,q,a,x = ch
    setup, code = parts(x)
    md, py = nb.v4.new_markdown_cell, nb.v4.new_code_cell
    doc = nb.v4.new_notebook(metadata={'kernelspec':dict(name='python3',display_name='Python 3',language='python')})
    target = json.loads((root/'results'/f'{n}.json').read_text())['value']
    doc.cells = [
        md(f'# 第6巻　{n}　{title}\n\n'+'\n\n'.join(lines)+f'\n\n関連文献　[{refs}]（巻末の番号）'),
        md('## 実験の準備\n\n付属の requirements.txt で環境を準備し、先頭から実行する。倍精度で計算し、乱数を初期化する。'),
        py(setup),md('## '+x[1]),py(code.replace("plt.show()", "from IPython.display import display\ndisplay(fig)\nplt.close(fig)")),
        md(f'**参照値**　{x[4]}　{target:.6g}\n\n'+caption),md('## 演習\n\n'+q),
        md('<details><summary>解答例を開く</summary>\n\n'+a+'\n\n</details>')]
    for i,c in enumerate(doc.cells):
        c.id = f'vol6-{n}-{i}'
    path = root/'notebooks'/f'N{n}.ipynb'
    nb.validate(doc)
    nb.write(doc,path)
    if '--test' in sys.argv:
        checked = nb.read(path,as_version=4)
        checked.cells.append(py(f"assert np.isclose(value,{target!r},rtol=1e-4,atol=1e-7),value"))
        shell = InteractiveShell.instance()
        shell.reset(new_session=True)
        from matplotlib_inline.backend_inline import configure_inline_support
        configure_inline_support(shell, "inline")
        with capture_output() as cap:
            for cell in checked.cells:
                if cell.cell_type == 'code':
                    result = shell.run_cell(cell.source)
                    result.raise_error()
        assert len(shell.user_ns["fig"].axes) and any("image/png" in o.data for o in cap.outputs),cap.stderr
        print(n,cap.stdout.strip(),cap.stderr,flush=True)

if __name__ == '__main__':
    for ch in chapters():
        if '--even' in sys.argv and int(ch[0])%2: continue
        if '--odd' in sys.argv and not int(ch[0])%2: continue
        create(ch)
