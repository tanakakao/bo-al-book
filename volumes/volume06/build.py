"""Build the web and distribution editions alongside volume 5 on gh-pages."""
import json,os,sys,subprocess,zipfile,shutil,re
from pathlib import Path
from html import escape as e, unescape
from edition import root,series,stem,title,content,base,revision
from print_book import build as print_pdf

def web(out):
    assets=out.parent/'volume05'
    dest=out/'web'
    dest.mkdir(exist_ok=True,parents=True)
    shutil.copytree(root/'figures',dest/'figures',dirs_exist_ok=True)
    shutil.copyfile(assets/'web/book.css',dest/'book.css')
    shutil.copyfile(root/'style.css',dest/'volume06.css')
    parts=list(content())
    formulas={}
    def slot(s):
        return f'@@{formulas.setdefault(s,len(formulas))}@@'
    def fmt(s):
        t=re.sub(r'\$[^\$]+\$',lambda m:'<span class="math inline">'+slot(unescape(m[0]))+'</span>',e(s))
        return re.sub(r'文献\[(\d+(?:,\d+)*)\]',lambda m:'文献['+', '.join(f'<a href="references.html#ref{i}">{i}</a>' for i in m[1].split(','))+']',t)
    def render(key,name,part,body,nav):
        context=f'<p class="section-context">{part}</p>' if part else f'<p class="edition">{series}</p>'
        return f'''<!doctype html>
<html lang="ja"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{e(name)} | 第6巻</title>
<link rel="canonical" href="{base}web/{key}.html">
<link rel="stylesheet" href="book.css">
<link rel="stylesheet" href="../../volume05/web/math.css">
<link rel="stylesheet" href="volume06.css"></head><body>
<a class="skip" href="#content">本文へ移動</a>
<header class="site-header"><div class="inner">
<a class="book-name" href="index.html">第6巻 {title}</a>
<nav aria-label="共通ナビゲーション"><a href="index.html#toc">目次</a><a href="../{stem}.pdf">PDF</a><a href="../">教材・制作資料</a></nav>
</div></header>
<main id="content" class="content">{context}<h1>{e(name)}</h1>
{body}
<nav class="chapter-nav" aria-label="前後の章">{nav}</nav></main>
<footer class="site-footer">tanakako ／ 第1版 rc3　·　<a href="../../">シリーズ一覧</a>　·　<a href="../LICENSE.md">利用条件</a></footer>
</body></html>
'''
    def go(i,caption=None,cl=''):
        k,t=parts[i][:2]
        return f'<a class="{cl}" href="{k}.html">{caption or t}</a>'
    summary=[]
    docs={}
    for i,(key,name,part,nodes) in enumerate(parts):
        n=key[-2:] if key.startswith('chapter-') else ''
        j=str(int(n)) if n else ''
        if part=='part':
            summary.append('<h3>'+go(i)+'</h3>')
        else:
            summary.append('<p>'+go(i)+'</p>')
        sub=[]
        chunks=[]
        eq=0
        for kind,*args in nodes:
            v=args[0]
            if kind=='p':
                t='<p>'+fmt(v)+'</p>'
            elif kind=='h':
                sec=len(sub)+1
                a=('sec-'+j+'-'+str(sec)) if j else ('s'+str(sec))
                h=(j+'.'+str(sec)+'　' if j else '')+v
                sub.append(f'<li><a href="#{a}">{h}</a></li>')
                t=f'<h2 id="{a}">{h}</h2>'
            elif kind=='block':
                desc,anchor=args[1:]
                t=f'<div class="statement" id="{anchor}"><strong>{e(v)}</strong><p>{fmt(desc)}</p></div>'
            elif kind=='proof':
                t=f'<p><strong>証明</strong>　{fmt(v)}</p>'
            elif kind=='entry':
                t=f'<p class="index-entry"><a href="chapter-{args[1]}.html#{args[2]}">{e(v)}</a></p>'
            elif kind=='eq':
                eq+=1
                f=slot('$$'+v+'\\tag{'+j+'.'+str(eq)+'}$$')
                t=f'<div class="math display" tabindex="0">{f}</div>'
            elif kind=='fig':
                t=f'<figure><img src="figures/{v}.png" alt="実習{v}のグラフ。{e(args[1].split("。")[0])}"><figcaption>{fmt(args[1])}</figcaption></figure>'
            elif kind=='table':
                rows=args[1]
                head=''.join('<th scope="col">'+e(c)+'</th>' for c in rows[0])
                cells=''.join('<tr>'+''.join('<td>'+e(c)+'</td>' for c in r)+'</tr>' for r in rows[1:])
                t=f'<div class="table-scroll" tabindex="0"><table><caption>{e(v)}</caption><thead><tr>{head}</tr></thead><tbody>{cells}</tbody></table></div>'
            elif kind=='code':
                t='<pre tabindex="0"><code>'+e(v)+'</code></pre>'
            elif kind=='links':
                links='　'.join(f'<a href="references.html#ref{k}">[{k}]</a>' for k in args[1])
                t=f'<p><a href="appendix-b.html#s{j}">解答例</a>　·　<a href="https://github.com/tanakakao/bo-al-book/blob/main/volumes/volume06/notebooks/N{n}.ipynb">Notebook N{n}</a>　·　関連文献　{links}</p>'
            elif kind=='cite':
                auth,work,url,desc=args[1:]
                t=f'<p id="ref{v}" class="csl-entry">[{v}] {e(auth)}　<a href="{url}">{e(work)}</a><br>{e(desc)}</p>'
            chunks.append(t)
        nav=(go(i-1,'← '+parts[i-1][1]) if i else '<a href="index.html">目次へ</a>')
        nav+=go(i+1,parts[i+1][1]+' →','next') if i+1<len(parts) else '<a class="next" href="index.html">目次へ</a>'
        opened=' open' if len(sub)<10 else ''
        local=f'<details class="chapter-toc"{opened}><summary>このページの目次</summary><ul>{"".join(sub)}</ul></details>'
        docs[key]=render(key,name,part if part!='part' else '',local+'\n'.join(chunks),nav)
    docs['index']=render('index','第6巻　'+title,'',f'''<p>tanakako ／ 第1版 公開候補 rc3</p>
<p>運転ごとに履歴が一本ずつ増えるとき、どの時間軸で予測し、次の操作と測定をどう選ぶか。全11部36章で定義と証明をたどり、実験で確かめます。</p>
<p class="main-links">{go(0,'はじめから読む','read-button')}<a href="../{stem}_materials.zip">実習教材 ZIP</a></p>
<section class="book-toc"><h2 id="toc">目次</h2>{''.join(summary)}</section>''',go(0))
    js="""const k=require('katex'),fs=require('fs')
    const list=JSON.parse(fs.readFileSync(0,'utf8')).map(s=>{
        const d=s.startsWith('$$'),n=d?2:1
        return k.renderToString(s.slice(n,-n),{displayMode:d,throwOnError:true,strict:'error'})
    })
    process.stdout.write(JSON.stringify(list))"""
    rendered=json.loads(subprocess.check_output(['node','-e',js],input=json.dumps(list(formulas)).encode(),cwd=root))
    for k,h in docs.items():
        (dest/(k+'.html')).write_text(re.sub('@@([0-9]+)@@',lambda m:rendered[int(m[1])],h),encoding='utf8')
    css=(assets/'index.html').read_text(encoding='utf8').split('<style>')[1].split('</style>')[0]
    (out/'index.html').write_text(f'''<!doctype html>
<html lang="ja"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<link rel="canonical" href="{base}"><title>第6巻 {title} | {series}</title>
<style>{css}</style></head><body><main>
<nav aria-label="シリーズ"><a href="../">シリーズ一覧</a></nav>
<header><p>{series}</p><h1>第6巻 {title}</h1>
<p lang="en">Gaussian Processes for Time Series and Functional Data in Sequential Decision Making</p>
<p>tanakako ／ 第1版 公開候補 rc3 ／ 2027年1月1日</p></header>
<p>逐次的に届く観測と一本の曲線をどう区別するか。時系列予測、動的ベイズ最適化、関数入出力GP、測定の選択を全11部36章と付録A〜Eで扱います。</p>
<p class="lead"><a href="web/"><strong>ウェブ版を読む</strong></a>　·　<a href="{stem}.pdf">第6巻 PDF（rc3）</a></p>
<h2>実習と原稿</h2><ul><li><a href="{stem}_materials.zip">Python実習・原稿・実験記録（ZIP）</a></li>
<li><a href="web/appendix-a.html">実行手順</a>　·　<a href="web/appendix-d.html">実装索引</a>　·　<a href="web/appendix-e.html">定義・命題索引</a></li>
<li><a href="https://github.com/tanakakao/robotorchan/tree/{revision}">実験に使用したrobotorchan</a></li></ul>
<h2>目的から読む</h2><ul>
<li><a href="web/chapter-19.html">第19章　急変に追従する逐次実験</a></li>
<li><a href="web/chapter-27.html">第27章　関数入力ガウス過程</a></li>
<li><a href="web/chapter-31.html">第31章　曲線の目標を使う探索とスカラー化の比較</a></li>
<li><a href="web/chapter-36.html">第36章　同じ6月末を起点にした実測比較</a></li></ul>
<h2>改訂内容</h2><p>全36章に定義、仮定、証明と理論演習を加えました。第27章では関数入力核の半正定値性と離散化誤差を導きます。巻末に108問の解答を収録しました。</p>
<p>前版　<a href="BO_AL_book_vol6_rc2.pdf">rc2 PDF</a>　·　<a href="BO_AL_book_vol6_rc2_materials.zip">rc2 教材</a>　·　<a href="BO_AL_book_vol6_rc1.pdf">rc1 PDF</a>　·　<a href="BO_AL_book_vol6_rc1_materials.zip">rc1 教材</a></p>
<footer><a href="LICENSE.md">利用条件</a> · <a href="https://github.com/tanakakao/bo-al-book/tree/main/volumes/volume06">制作資料</a></footer>
</main></body></html>
''',encoding='utf8')
    shutil.copyfile(root/'LICENSE.md',out/'LICENSE.md')
    shutil.copytree(root/'LICENSES',out/'LICENSES',dirs_exist_ok=True)
    print(len(docs),'web pages,',len(formulas),'distinct formulas')

def archive(out):
    with zipfile.ZipFile(out/(stem+'_materials.zip'),'w',compression=zipfile.ZIP_DEFLATED) as z:
        for path in sorted(root.rglob('*')):
            rel=path.relative_to(root)
            if not path.is_file() or any(part.startswith(('.','__')) for part in rel.parts):continue
            if len(rel.parts)>1 and rel.parts[0] not in ('notebooks','figures','LICENSES','results'):continue
            if rel.name in ('package-lock.json','package.json'):continue
            z.write(path,'volume06/'+str(rel))

if __name__=='__main__':
    out=Path(sys.argv[1]).resolve()
    out.mkdir(parents=True,exist_ok=True)
    if '--archive-only' not in sys.argv:
        web(out)
        if '--web-only' not in sys.argv:
            print_pdf(out)
    archive(out)
