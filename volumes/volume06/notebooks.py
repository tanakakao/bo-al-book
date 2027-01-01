"""Create standalone chapter notebooks. Optional --test resets the IPython namespace per chapter."""
import json
import re
import sys
from IPython.core.interactiveshell import InteractiveShell
from IPython.utils.capture import capture_output
import nbformat as nb
from theory import theory, markdown
from run import blocks, cells, root

def chapters():
    manuscript = (root / 'chapters.md').read_text(encoding='utf8')
    for section, x in zip(re.split(r'(?m)^# ',manuscript)[1:], blocks(), strict=True):
        header, *lines = section.strip().splitlines()
        title, refs = header.split(' | ')
        n, title = title.split(' ',1)
        assert n == x[0] and [s[:2] for s in lines[-3:]] == ['> ','? ','! ']
        formal, _, _, _, _, source = theory[n]
        papers = {i for m in re.findall(r'文献\[([\d,]+)\]',source) for i in m.split(',')}
        refs = ','.join(sorted(set(refs.split(',')) | papers, key=int))
        lead = '応用　'+title if formal!=title else '実測例　'+title.split('　')[-1]
        yield n,formal,refs,['## '+lead]+lines[:-3],*[s[2:] for s in lines[-3:]],x

def parts(x):
    pre, body, end = cells(x)
    imports, rest = pre.split('fig, ax =',1)
    creation, helpers = rest.split('def dist',1)
    return (imports+'\ndef dist'+helpers).strip(), 'fig, ax ='+creation+body+'\n'+end

from compare import comparisons, finish

def expanded():
    extra = (root/'depth.txt').read_text(encoding='utf8').strip().split('@')[1:]
    parts = {}
    for entry,exp in zip(extra,comparisons(),strict=True):
        n,raw = entry.strip().split(' ',1)
        lines = raw.splitlines()
        assert exp[0]==n and [v[:2] for v in lines[-3:]]==['> ','? ','! ']
        result = json.loads((root/'results'/f'C{n}.json').read_text(encoding='utf8'))
        assert result['columns']==exp[2]
        parts[n]=(lines[0],lines[1:-3],*[v[2:] for v in lines[-3:]],exp,result)
    assert len(parts)==36
    return parts

extras=expanded()
design={line[:2]:line[3:].splitlines() for line in re.split(r'(?m)^(?=\d\d )',(root/'design.txt').read_text(encoding='utf8'))[1:]}

def create(ch):
    n,title,refs,lines,caption,q,a,x = ch
    setup, code = parts(x)
    md, py = nb.v4.new_markdown_cell, nb.v4.new_code_cell
    doc = nb.v4.new_notebook(metadata={'kernelspec':dict(name='python3',display_name='Python 3',language='python')})
    target = json.loads((root/'results'/f'{n}.json').read_text())['value']
    name,depth,read,q2,a2,exp,results = extras[n]
    sources=sorted(set(map(int,refs.split(',')))|{int(i) for m in re.findall(r'文献\[([\d,]+)\]',''.join(depth)) for i in m.split(',')})
    refs=', '.join(str(i) for i in sources)
    doc.cells = [
        md(f'# 第6巻　{n}　{title}\n\n'+'\n\n'.join(lines)+f'\n\n関連文献　[{refs}]（巻末の番号）'),
        md('## 実験の準備\n\n付属の requirements.txt で環境を準備し、先頭から実行する。倍精度で計算し、乱数を初期化する。'),
        py(setup),md('## '+x[1]),py(code.replace("plt.show()", "from IPython.display import display\ndisplay(fig)\nplt.close(fig)")),
        md(f'**参照値**　{x[4]}　{target:.6g}\n\n'+caption),md('## 演習\n\n'+q),
        md('<details><summary>解答例を開く</summary>\n\n'+a+'\n\n</details>')]
    doc.cells.insert(1,md('## '+name+'\n\n'+'\n\n'.join(depth)))
    doc.cells[7:7]=[md('## 比較実験　'+exp[1]+'\n\n基本実習から続けて実行する。条件を変える前に、元の比較表を保存しておく。'),
        py(exp[3]+'\n'+finish(exp[2])),md(read),md('## '+design[n][0]+'\n\n'+design[n][1])]
    doc.cells.extend([md('## 発展演習\n\n'+q2),
        md('<details><summary>解答例を開く</summary>\n\n'+a2+'\n\n</details>')])
    _, nodes, _, question, solution, _ = theory[n]
    doc.cells[0].source = '\n\n'.join(lines)+f'\n\n関連文献　[{refs}]（巻末の番号）'
    doc.cells[:0] = [md(f'# 第6巻　{n}　{title}'), md('\n\n'.join(markdown(nodes)))]
    doc.cells.extend([md('## 理論演習\n\n'+question),
        md('<details><summary>解答例を開く</summary>\n\n'+solution+'\n\n</details>')])
    for i,c in enumerate(doc.cells):
        c.id = f'vol6-{n}-{i}'
    path = root/'notebooks'/f'N{n}.ipynb'
    nb.validate(doc)
    nb.write(doc,path)
    if '--test' in sys.argv:
        checked = nb.read(path,as_version=4)
        checked.cells.append(py(f"assert np.isclose(value,{target!r},rtol=1e-4,atol=1e-7),value"))
        checked.cells.append(py(f"np.testing.assert_allclose(table.to_numpy(),{results['rows']!r},rtol=1e-4,atol=1e-7)"))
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
        print(n, "OK", len(results["rows"]), "rows", cap.stderr.strip(), flush=True)

if __name__ == '__main__':
    for ch in chapters():
        if '--even' in sys.argv and int(ch[0])%2: continue
        if '--odd' in sys.argv and not int(ch[0])%2: continue
        create(ch)
