"""Shared ordered content for XeLaTeX, website and notebook experiments."""
import json
import re
from run import root
from theory import theory
from notebooks import chapters,extras,design

title='時系列・関数データのガウス過程と逐次意思決定'
series='Pythonで学ぶベイズ最適化・能動学習'
stem='BO_AL_book_vol6_rc3'
revision='047f260cd6910b70917e6398c322eb52e1f768ae'
base='https://tanakakao.github.io/bo-al-book/volume06/'
refs=[line.split('|') for line in (root/'references.txt').read_text(encoding='utf8').splitlines()]
data=list(chapters())
starts={}
for chunk in re.split(r'(?m)^(?=\d\d )',(root/'parts.txt').read_text(encoding='utf8').strip())[1:]:
    n,body=chunk.split(' ',1)
    starts[n]=body.splitlines()
roman='I II III IV V VI VII VIII IX X XI'.split()
assert len(starts)==11 and len(data)==36
parts={n:'第'+j+'部　'+p[0] for j,(n,p) in zip(roman,starts.items())}
def num(x):
    if x==0:return '0'
    return format(x,'.6g')
def read(n):
    return json.loads((root/'results'/f'{n}.json').read_text())
def prose(lines):
    for s in lines:
        if s.startswith('## '):yield ('h',s[3:])
        elif s.startswith('$$'):yield ('eq',s[2:-2])
        else:yield ('p',s)

assert len(design)==36
def content():
    yield 'preface','はじめに','',[
        ('p','金曜の焼成を終えると、一時間分の温度履歴が残る。強度が判明するのは月曜だ。土曜の条件を決めるとき、何を学習に使えるだろう。'),
        ('p','運転を日付順に並べると、試験成績が届くまでの遅れや、時間とともに変化する炉の状態が見えてくる。一方、一回の運転に目を移すと、昇温から冷却までが一本の曲線になる。運転の順番と、一本の曲線の内側の時刻には、別々の役割がある。'),
        ('p','本巻では、この二つの見方を行き来しながら、何を予測し、どの測定に予算を使い、どの操作を次に試すかを考える。第2巻のガウス過程（GP）回帰、第3巻のベイズ最適化（BO）、第4巻の能動学習（AL）を前提にする。第5巻で文脈付き最適化を学んだ読者には、文脈が判明する時点を変える第20章が接点になる。'),
        ('h','定義と証明の読み方'),
        ('p','各部の冒頭には共通の問いを置いた。各章では定義で対象を定め、仮定の下で示せる結論を述べ、その根拠をたどる。定理・補題・命題の番号は種類ごとに章内で振った。付録Eから該当箇所を引ける。'),
        ('p','基礎となるのは第1章の条件付き期待値と第2章の正規分布の条件付けである。第9章では状態、第21章では将来の予測点、第33章では曲線の未測定部分を同じ公式の異なる予測対象として扱う。式を読むときは、何に条件付け、何を平均しているかを確かめる。'),
        ('h','記号と規約'),
        ('p',r'$E$ は期待値、$P$ は確率、$N(m,C)$ は平均 $m$、共分散 $C$ の正規分布を表す。一変量でも第2引数は分散とする。既存データによる条件付けを省く場合、平均と共分散はその時点の事後量である。'),
        ('p',r'ベクトルは原則として列とし、転置を $\top$、トレースを $\operatorname{tr}$、行列式を $\det$ と書く。$A\succeq0$ は実対称半正定値、$A\succ0$ は正定値を示す。逆行列の記号は実装で逆行列を作る指示ではない。'),
        ('p',r'$t$ は系列の時点、$s$ は曲線内の座標、$x$ は設計変数、$u$ は入力曲線を表すのが基本である。各章の定義を優先する。対数は自然対数とし、情報量の単位はナットとする。'),
        ('h','目的に応じた読み方'),
        ('p','将来を予測したい読者は第1〜3章で評価の起点と対象を決め、周期なら第4〜6章、欠測なら第9・13章へ進む。第35章で一年先までの予測を過去の記録と照合できる。'),
        ('p','実験を選びたい読者は第17〜20章で操作の結果、第21〜23章で将来の予測への貢献に注目する。評価時刻と結果を受け取る時刻を紙に書いてからコードを読む。'),
        ('p','曲線を使う読者は第24〜26章で座標と積分重みを定める。第27〜34章で入力、出力、目的を組み替え、第36章でまだ観測していない年の後半を復元する。'),
        ('h','定理を実装で確かめる'),
        ('p','理論の条件とコード上の照合箇所を対応させる。数値が一致しても、別の初期分布や別の観測機構で結論が保たれるとは限らない。'),
        ('table','読解の手引き　同じ計算を別の形で確かめる',[
            ['章','照合する量','固定する条件'],
            ['第8章','解析核と状態遷移','定常初期分布'],
            ['第9章','終端の条件付き平均','初期分散と欠測位置'],
            ['第10章','解析分散と経路の分散','初期値と革新分散'],
            ['第27章','積分距離と核行列','求積則と学習後の尺度'],
            ['第34章','同時確率と周辺確率','格子と同時標本']]),
        ('h','実習と検証'),
        ('p','基本実習を実行して図と指標を照合した後、比較実験で条件を変える。各章のコードは付録Aの共通処理から始め、基本実習、比較実験の順に実行する。配布Notebookには準備と表示の処理も含めた。演習・発展演習・理論演習の解答は付録Bにまとめた。'),
        ('p','比較表は章ごとに独立した計算である。特に記さない限り実験は合成データを使う。特定の手法が勝ったときは、生成式に有利な仮定がなかったかを確かめてほしい。文献番号は考え方を深めるための参照先を示す。実験は本書用に設計したものである。')]
    solutions=[]
    for n,t,links,lines,cap,q,a,x in data:
        j=str(int(n))
        if n in starts:
            part=parts[n]
            _,case,intro,*tail=starts[n]
            yield 'part-'+n,part,'part',[
                ('h',case),('p',intro),('table','導入例　'+case,[r.split('|') for r in tail[:-3]]),
                ('h',tail[-3]),('p',tail[-2]),('p',tail[-1])]
        name,deep,reading,q2,a2,exp,res=extras[n]
        title0='第'+j+'章　'+t
        table=[exp[2]]+[[num(v) for v in row] for row in res['rows']]
        refs0=sorted(set(map(int,links.split(',')))|{int(i) for m in re.findall(r'文献\[([\d,]+)\]',''.join(deep)) for i in m.split(',')})
        _, formal, _, q3, a3, _ = theory[n]
        nodes=[*formal,*prose(lines),('h',name),*prose(deep),
               ('h','基本実習　'+x[1]),('code',x[-1]),('fig',n,'図'+j+'.1　'+x[1]+'。'+cap),
               ('p','実行結果　'+x[4]+'　'+num(read(n)['value'])),
               ('h','比較実験　'+exp[1]),('code',exp[3]),
               ('table','表'+j+'.1　'+exp[1],table),('p',reading),
               ('h',design[n][0]),('p',design[n][1]),('h','演習'),('p','問'+j+'.1　'+q),('p','問'+j+'.2　'+q2),('p','問'+j+'.3　理論演習　'+q3),('links',n,refs0)]
        solutions.extend([('h',title0),('p','問'+j+'.1　'+a),('p','問'+j+'.2　'+a2),('p','問'+j+'.3　'+a3)])
        yield 'chapter-'+n,title0,part,nodes
    yield 'appendix-a','付録A　実習環境と数値計算','',[
        ('h','実行環境を固定する'),
        ('p','Python 3.12とGitを用意し、教材ZIPの展開先で新しい仮想環境を有効にする。依存するrobotorchanのコミットは047f260に固定した。次のコマンドでインストールし、配布値に対して検証する。'),
        ('code','python -m pip install -r requirements.txt\npython notebooks.py --test'),
        ('p','検証はNotebookを再生成するため、編集したノートは別の場所へ保存する。検証後に第2章の数値を更新したいときは python run.py 02、次に python compare.py 02 を実行する。どちらも参照値を上書きするので原本を残す。'),
        ('table','表A.1　検証した環境',[['計算環境','版'],['PyTorch / BoTorch','2.9.1 CPU / 0.18.1'],['GPyTorch / linear-operator','1.15.2 / 0.6.1'],['NumPy / SciPy','2.4.6 / 1.17.1'],['pandas / statsmodels','2.3.3 / 0.14.6']]),
        ('h','基本実習の共通コード'),
        ('p','以下の処理は各章の先頭で実行する。基本実習の後で print(result) と plt.show() を実行すれば値と図を確認できる。比較実験は変数を引き継ぎ、最後に print(rows) で各行を表示する。'),
        ('code',(root/'common.py').read_text(encoding='utf8').strip()),
        ('p','posterior は平均ゼロ、独立で共通分散の観測雑音を仮定する。fit の反復上限は35で、収束を保証する値ではない。探索が不安定なら、候補順位と制約違反を記録して上限を変える。'),
        ('h','計算結果をどう検査するか'),
        ('p','乱数を固定しても、最適化の停止箇所や行列の分解で小さな差が出る。検査では各指標と全比較表の各セルを元の数値と照合し、絶対許容差を $10^{-7}$、相対許容差を $10^{-4}$ とする。紙面は原則として有効数字6桁に丸めている。'),
        ('p','行列の対称性、正の分散、入力と出力の形状を先に確認する。対称な二つの候補が同点の場合は位置だけの照合では不十分である。第22章で位置が逆側へ変わったら、その地点と鏡像の地点での得点差も調べる。')]
    yield 'appendix-b','付録B　演習解答','',solutions
    rows=extras['19'][-1]['pairs']
    log=[('p','第19章の比較実験の各組を示す。差は直近6件の損失から全履歴の損失を引いた値である。各組で初期の8点を共有する。')]
    for i in range(3):
        block=rows[10*i:10*i+10]
        log.extend([('h','最適位置の変化幅　'+num(block[0][0])),('table',f'表C.{i+1}　7回分の累積損失',[['種','全履歴','直近6件','差']]+[[str(k),num(a),num(b),num(b-a)] for _,k,a,b in block])])
    log.extend([('h','基本実習と比較実験の条件差'),('p','基本実習の5組では初期点生成の直後に探索へ入る。比較実験の10組は初期点生成後に再度乱数種を指定した。両方で同じ番号の種が現れても独立な15組としてまとめない。')])
    yield 'appendix-c','付録C　動的最適化の試行記録','',log
    api=[('p','表中の名前は基本実習と比較実験で使う公開APIである。各章の import 行から呼び出し元を確認できる。')]
    for n,label in parts.items():
        api.append(('h',label))
        end=next((int(k) for k in parts if k>n),37)
        for k in range(int(n),end):
            import ast
            code=data[k-1][-1][-1]+'\n'+extras[f'{k:02}'][-2][-1]
            names=[a.name for t in ast.walk(ast.parse(code)) if isinstance(t,ast.ImportFrom) for a in t.names]
            if k==7:names.insert(0,'SingleTaskGP')
            api.append(('p',f'第{k}章　'+data[k-1][1]+'　／　'+('、'.join(dict.fromkeys(names)) or '配列演算と共通関数')))
    yield 'appendix-d','付録D　実装索引','',api
    index=[('p','章別に定義と主要な結果を並べた。項目から本文へ移動できる。')]
    for n, (topic, _, entries, *_) in theory.items():
        index.extend([('h','第'+str(int(n))+'章　'+topic), *entries])
    yield 'appendix-e','付録E　定義・命題索引','',index
    yield 'references','参考文献','',[('cite',i,*r) for i,r in enumerate(refs,1)]+[
        ('h','第6巻　'+title),('p','tanakako　／　第1版 公開候補 rc3　／　2027年1月1日'),
        ('p','本文・図表は CC BY 4.0、コードは BSD-3-Clause、独自の合成データは CC0 1.0。第三者の資料は各配布元の条件に従う。教材の LICENSE.md を参照。')]
