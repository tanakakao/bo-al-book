"""Build the illustrated web edition and the print edition from the same source."""
import json, re, math, base64, subprocess, os, sys, zipfile
from pathlib import Path
from html import escape as e
from pygments import highlight
from pygments.lexers import PythonLexer
from pygments.formatters import HtmlFormatter
from notebooks import root, chapters
from playwright.sync_api import sync_playwright

out=Path(sys.argv[1]).resolve()
out.mkdir(parents=True,exist_ok=True)
stem='BO_AL_book_vol6_rc1'
book='時系列・関数データのガウス過程と逐次意思決定'
series='Pythonで学ぶベイズ最適化と能動学習'
rev='047f260cd6910b70917e6398c322eb52e1f768ae'
source='https://github.com/tanakakao/bo-al-book/tree/main/volumes/volume06'
data=list(chapters())
starts={}
for item in re.split(r'(?m)^(?=\d\d )',(root/'parts.txt').read_text(encoding='utf8').strip())[1:]:
    key,body=item.strip().split(' ',1)
    starts[key]=body.splitlines()
assert len(data)==36 and len(starts)==11
numbers={}
titles={}
pages=[]
def page(key,tag,section,body,style=''):
    i=len(pages)+5
    numbers[key]=i
    pages.append(f'<section class="sheet {style}" id="{key}"><header><span>{tag}</span><a href="#toc">第6巻　／　目次</a></header><div class="contents">{body}</div><footer><a href="#cover">{section}</a><b>{i:03}</b></footer></section>')

formulas={}
def fmt(s):
    def mathslot(m):
        t=m[0]
        return f'@@{formulas.setdefault(t,len(formulas))}@@'
    return e(re.sub(r'\$\$.*?\$\$|\$[^$]+\$',mathslot,s))
def line(s):
    if s.startswith('## '):return '<h3>'+fmt(s[3:])+'</h3>'
    if s.startswith('$$'):return '<div class="math">'+fmt(s)+'</div>'
    return '<p>'+fmt(s)+'</p>'
def table(rows):
    html='<table>'
    for i,row in enumerate(rows):
        tag='td' if i else 'th'
        html+='<tr>'+''.join(f'<{tag}>{e(str(t))}</{tag}>' for t in row)+'</tr>'
    return html+'</table>'
def py(s):
    return '<pre class="code">'+highlight(s,PythonLexer(),HtmlFormatter(nowrap=True))+'</pre>'
def val(n):
    return json.loads((root/'results'/f'{n}.json').read_text())
def listing(n,k):
    return f'<a href="#{n}" class="line">{k}<span>{numbers[n]:03}</span></a>'

for n,title,refs,lines,caption,q,a,x in data:
    if n in starts:
        j=list(starts).index(n)+1
        name,scenario,intro,*rest=starts[n]
        titles[n]=name
        sub,main,last=rest[-3:]
        tbl=table([s.split('|') for s in rest[:-3]])
        part=f'第{j}部　{name}'
        page('part'+n,'PART　%02d'%j,book,f'''<div class="index">PART　{j:02}</div><h2>{name}</h2>
        <h3>{scenario}</h3><p>{intro}</p>{tbl}<h3>{sub}</h3><p>{main}</p>
        <div class="note">{last}</div>''','part')
    links='　'.join(f'<a href="#ref{i}">[{i}]</a>' for i in refs.split(','))
    page('ch'+n,part,book,f'''<div class="index">CHAPTER　{n}</div><h2>{title}</h2>
    <p class="lead">{fmt(lines[0])}</p>{''.join(map(line,lines[1:]))}
    <p class="question"><b>演習 {n}</b>{fmt(q)}</p>
    <div class="answer"><b>解答例</b>{fmt(a)}</div>
    <div class="refs">関連文献　{links}　　 <a href="#lab{n}">実習 N{n} へ →</a></div>''')
    image=base64.b64encode((root/'figures'/f'{n}.png').read_bytes()).decode()
    page('lab'+n,f'実習 N{n}　{title}',f'第{int(n)}章　／　共通コードは付録A',f'''<h2>{x[1]}</h2>
    <figure><img src="data:image/png;base64,{image}" alt="{x[1]}。横軸は{x[2]}、縦軸は{x[3]}。{e(caption)}"></figure>
    <div class="metric"><span>{x[4]}</span><strong>{val(n)["value"]:.6g}</strong></div>
    <p class="caption">{fmt(caption)}</p>{py(x[-1])}''','lab')

page('setup','付録 A　／　再現手順',book,f'''<h2>実験を再現する</h2>
<p>Python 3.12 と Git を用意し、配布する教材ZIPを展開する。展開先で仮想環境を作り、環境を選んでから次を実行する。requirements.txt は robotorchan の版をコミット単位で指定している。</p>
<pre>python -m pip install -r requirements.txt
python run.py 01 02
python notebooks.py --test</pre>
<h3>一章だけ試す</h3><p>Jupyter や VS Code で notebooks/N01.ipynb を開く。作成した環境をカーネルに指定し、上から実行する。各ファイルには準備を含めてある。紙面では実験の主要部分を掲載した。共通の初期化と関数は次ページに示す。</p>
<h3>再計算の範囲</h3><p>run.py は与えた番号の図と数値を書き換える。引数を省くと全章が対象になる。配布値と照合したい場合は元の教材を残し、先に notebooks.py --test を実行する。このコマンドはNotebookを再生成するので、試行錯誤はコピーで行う。</p>
<h3>検証に使った環境</h3>
{table([['依存先','版'],['robotorchan','047f260　／　2027年1月1日確認'],['PyTorch ／ BoTorch','2.9.1 CPU ／ 0.18.1'],['GPyTorch ／ linear-operator','1.15.2 ／ 0.6.1'],['NumPy ／ SciPy','2.4.6 ／ 1.17.1'],['pandas ／ statsmodels','2.3.3 ／ 0.14.6']])}
<p class="caption">数値は倍精度で計算し、原則として有効数字6桁で示す。最適化の停止条件、計算機、線形代数ライブラリで差が生じる。小さい差では候補の順位と制約充足も確認する。</p>''')
page('code','付録 A　／　共通コード',book,f'''<h2>各章の前に一度実行する処理</h2>
<p class="caption">次のコードの後に各実習のコードを置く。最後に print(result) と plt.show() を加える。Notebookでは軸名と凡例の設定、数値の有限性の確認、図の表示までを含む。</p>
{py((root/'common.py').read_text(encoding='utf8'))}
<h3>二種類の計算</h3><p class="caption">posterior は平均ゼロ、共通の独立な観測雑音を仮定し、潜在関数の共分散を返す。小規模な行列で式を追うための実装である。fit は robotorchan のモデルに対し反復数の上限を35に設定する。収束の十分性は別に確認する。</p>''','tight')

r=val('19')['details']
rows=[['乱数シード','全履歴','直近6点','直近 − 全履歴']]+[[str(i),f'{a:.4f}',f'{b:.4f}',f'{b-a:+.4f}'] for i,(a,b) in enumerate(zip(r['full'],r['window']))]
years=[['評価年','GP','前年同月']]+[[str(1997+i),f'{a:.3f}',f'{b:.3f}'] for i,(a,b) in enumerate(val('35')['details']['by_year'])]
page('results','付録 B　／　実験記録',book,f'''<h2>平均で隠れる違いを読む</h2>
<h3>第19章　7回の操作による累積損失</h3><p>同じ初期条件を横に並べる。右端が負のとき直近6点の方が良い。</p>
{table(rows)}<p>各列の中央値は0.986と0.532。シード1と3では全履歴の方が良い。急変の時刻や振幅を変えたときにも差が続くかは、この5組だけからはわからない。</p>
<h3>第35章　年初に予測した12か月のRMSE（ppm）</h3>
{table(years)}<p>各年の月数が等しいため、各列の数値を二乗してから平均し、平方根を取ると全体のRMSEに戻る。教材の results/35.json には丸める前の値がある。</p>''','tight')
refs=[l.split('|') for l in (root/'references.txt').read_text(encoding='utf8').splitlines()]
for k in [0,6]:
    cites=''.join(f'<div class="cite" id="ref{i}"><b>[{i}]　{auth}</b><br><a href="{url}">{title}</a><br>{desc}</div>' for i,(auth,title,url,desc) in enumerate(refs[k:k+6],k+1))
    page('refs'+str(k),'付録 C　／　文献と出典',book,'<h2>'+('逐次実験と関数データ' if k else '予測モデルと検証')+'</h2>'+cites)
page('index','付録 D　／　実装索引',book,f'''<h2>操作から実習を探す</h2>
{table([['操作','主な入口','章'],['時間カーネルを作る','make_temporal_kernel','04'],['ラグをそろえる','autoregressive_rows','07'],['状態空間へ移す','matern_state_space','08'],['追従を採点する','dynamic_regret','17'],['評価日時を指定する','optimize_acqf_at_time','18'],['閉ループで提案する','run_dynamic_bo','19'],['関数を表現する','FunctionalData, FunctionalBasis','25〜30'],['曲線を入力する','make_functional_input_gp','27, 32'],['曲線を予測する','make_functional_output_gp','28, 29, 31'],['指令から応答を求める','make_function_to_function_gp','30'],['一部の座標を照会する','coordinate_posterior','29'],['目標曲線に近づける','make_curve_improvement','31'],['制約付き指令を作る','optimize_profile_acqf','32'],['測定波長を選ぶ','qFunctionalVariance','33'],['部分曲線を復元する','FunctionalBasis.fit_fpca','36']])}
<p class="caption">各名称の import 元は対応するNotebookで確認できる。<a href="https://github.com/tanakakao/robotorchan/tree/{rev}">実験に使用した実装</a>と<a href="{source}">本書の原稿</a>を参照。</p>
<h3>第6巻　{book}</h3><p class="caption">tanakako　／　第1版 公開候補 rc1　／　2027年1月1日<br>本文・図表は CC BY 4.0、コードは BSD-3-Clause、独自の合成データは CC0 1.0。第三者の資料は配布元の条件に従う。詳細は教材内の LICENSE.md に記載。</p>''','tight')
body=''.join(pages)
pages.clear()
waves=''
for i in range(26):
    def y(t):
        return 153+(i-12)*6 + (42+1.6*i)*math.sin(t*.012+i*.068)+24*math.cos(t*.021-i*.055)
    path=' '.join(f'{t},{y(t):.2f}' for t in range(0,760,3))
    color='#ffb879' if i==10 else '#6ed3c2'
    waves+=f'<polyline points="{path}" fill="none" stroke="{color}" stroke-width="{3 if i==10 else 1.2}" opacity="{1 if i==10 else .63}"/>'
    if i==10:
        waves+=''.join(f'<circle cx="{t}" cy="{y(t):.2f}" r="5.4" fill="#ffbe83" stroke="#0c2b42" stroke-width="2"/>' for t in [84,165,231,321,411,550,635])
front=f'''<section class="sheet cover" id="cover"><div class="contents">
<div class="series">{series}</div><div class="volume"><small>VOLUME　</small>06</div>
<h1>時系列・関数データの<br>ガウス過程と逐次意思決定</h1>
<div class="subtitle">時系列予測　／　動的ベイズ最適化　／　関数の能動学習</div>
<svg aria-hidden="true" viewBox="0 -20 750 335">{waves}</svg>
<div class="line" style="color:white">tanakako <span>第1版　公開候補 rc1</span></div></div></section>'''
def first(i,key,label,content):
    return f'<section class="sheet toc" id="{key}"><header><b>VOLUME　06</b><a href="#toc">目次</a></header><div class="contents"><h2>{label}</h2>{content}</div><footer><a href="#cover">{book}</a><b>{i:03}</b></footer></section>'
front+=first(2,'intro','いつ決めるか、何を一本と数えるか','''<p class="lead">金曜の焼成を終えると、一時間分の温度履歴が残る。強度が判明するのは月曜だ。土曜に次の条件を決めるとき、何を学習に使えるだろう。</p>
<p>実験を日付順に並べると、結果の到着が遅い試験や、時間とともに変化する炉の状態が見えてくる。一方、一回の運転に目を移すと、昇温から冷却までが一本の曲線になる。運転の順番と、一本の曲線の内側の時刻には、別々の役割がある。</p>
<p>この二つの見方を行き来して、何を予測し、どの測定に予算を使い、どの操作を次に試すかを決めるのが本巻の目標である。</p>
<h3>前提と読み方</h3><p>第2巻のガウス過程（GP）回帰、第3巻のベイズ最適化（BO）、第4巻の能動学習（AL）を前提にする。第5巻の文脈付き最適化を読んだ人は、文脈を知る時刻に注目して第20章を読むとよい。</p>
<h3>三つの読み進め方</h3>
<p><b>将来の値を当てたい</b>　まず第1〜3章で予測を採点する。周期が見えたら第4〜6章へ、欠測が多ければ第9・13章へ進み、第35章で過去に戻って試す。</p>
<p><b>次の実験を決めたい</b>　第17〜20章では操作の結果、第21〜23章では将来の予測への寄与に注目する。評価時刻と結果を受け取る時刻を紙に書いてからコードを読む。</p>
<p><b>曲線を扱いたい</b>　第24〜26章で座標と重みを確認する。第27〜34章で入力、出力、目的を組み替える。第36章で観測できなかった後半を復元する。</p>
<div class="note">章と実習の番号は共通である。演習は解答を隠して一度手で解き、実習の条件を一つだけ変えて確かめてほしい。実行手順は付録Aにまとめた。</div>''')
for lo,hi in [(1,20),(21,36)]:
    lines=''
    for n,title,*_ in data[lo-1:hi]:
        if n in starts:
            lines+='<h3><a href="#part'+n+'">第'+str(list(starts).index(n)+1)+'部　'+titles[n]+'</a></h3>'
        lines+=listing('ch'+n,f'<b>{n}</b>　{title}')
    if lo==21:
        lines+='<h3>付録</h3>'+''.join(listing(k,t) for k,t in [('setup','A　再現手順と共通コード'),('results','B　実験記録'),('refs0','C　文献と出典'),('index','D　実装索引・奥付')])
    front+=first(3 if lo==1 else 4,'toc' if lo==1 else 'toc2','目次　／　'+('予測から操作へ' if lo==1 else '測定から曲線の設計へ'),lines)
js="""const katex=require('katex'), fs=require('fs')
const v=JSON.parse(fs.readFileSync(0,'utf8')).map(s=>{
 const d=s.startsWith('$$'),n=d?2:1
 return katex.renderToString(s.slice(n,-n),{displayMode:d,throwOnError:true,strict:'error'})
})
process.stdout.write(JSON.stringify(v))"""
rendered=json.loads(subprocess.check_output(['node','-e',js],input=json.dumps(list(formulas)).encode()))
body=re.sub('@@([0-9]+)@@',lambda m:rendered[int(m[1])],body)
css=HtmlFormatter().get_style_defs('.code')+'\n'+(root/'style.css').read_text(encoding='utf8')
html=f'''<!doctype html><html lang="ja"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>第6巻　{book} ｜ {series}</title>
<link rel="stylesheet" href="../volume05/web/math.css"><style>{css}</style></head><body>
<nav aria-label="教材"><a href="../">全巻</a><a href="#toc">目次</a><a href="#index">実装索引</a><a href="{stem}.pdf">PDF</a><a href="{stem}_materials.zip">実習 ZIP</a></nav>{front}{body}</body></html>'''
file=out/'index.html'
file.write_text(html,encoding='utf8')
assert (out.parent/'volume05/web/math.css').is_file()
with sync_playwright() as w:
    browser=w.chromium.launch(executable_path=os.environ.get('CHROMIUM'),args=['--no-sandbox','--disable-gpu','--no-zygote','--disable-dev-shm-usage','--disable-software-rasterizer'])
    p=browser.new_page()
    p.goto(file.as_uri())
    p.emulate_media(media='print')
    p.evaluate('async()=>{await document.fonts.ready}')
    check="""() => Array.from(document.querySelectorAll('.sheet')).map(s=>{
      let f=s.querySelector('footer'),b=s.querySelector('.contents')
      let v=(f?f.getBoundingClientRect().top-10:s.getBoundingClientRect().bottom)-b.getBoundingClientRect().bottom
      let x=Array.from(s.querySelectorAll('pre,.math,.katex-display,.line,table')).filter(c=>c.scrollWidth>c.clientWidth+2)
      return [s.id,Math.floor(v),x.map(c=>c.tagName+':'+(c.scrollWidth-c.clientWidth))]
    }).filter(v=>v[1]<0||v[2].length)"""
    for cls in ['tight','tightest']:
        errors=p.evaluate(check)
        if not errors:break
        print(cls,errors,flush=True)
        for key,_,_ in errors:
            html=re.sub(f'class="sheet ([^"]*)" id="{key}"',lambda m:f'class="sheet {m[1]} {cls}" id="{key}"',html)
        file.write_text(html,encoding='utf8')
        p.reload()
        p.evaluate('async()=>{await document.fonts.ready}')
    assert not p.evaluate(check),p.evaluate(check)
    assert p.evaluate('Array.from(document.images).filter(i=>i.naturalWidth>0).length')==36
    assert p.evaluate("""Array.from(document.querySelectorAll('a[href^="#"]')).every(a=>document.getElementById(a.hash.slice(1)))""")
    print('pages',p.locator('.sheet').count())
    p.pdf(path=str(out/(stem+'.pdf')),print_background=True,prefer_css_page_size=True,outline=True)
    p.emulate_media(media='screen')
    for width in [360,390,1024]:
        p.set_viewport_size(dict(width=width,height=800))
        assert p.evaluate('document.documentElement.scrollWidth')==width
    browser.close()

with zipfile.ZipFile(out/(stem+'_materials.zip'),'w',compression=zipfile.ZIP_DEFLATED) as z:
    for path in sorted(root.rglob('*')):
        if path.is_file() and 'node_modules' not in path.relative_to(root).parts and not any(part.startswith(('.','__')) for part in path.relative_to(root).parts):
            z.write(path, 'volume06/'+str(path.relative_to(root)))
