"""XeLaTeX edition using the A4 geometry and heading hierarchy of volume 5."""
import re,sys,subprocess,shutil
from pathlib import Path
from edition import design,content,root,stem,series,title,base

def plain(s):
    return re.sub(r'([&%#_{}])',r'\\\1',s).replace('CO₂',r'CO\textsubscript{2}').replace('−',r'\ensuremath{-}').replace('≈',r'\ensuremath{\approx}').replace('μ',r'\ensuremath{\mu}')
def tex(s):
    return ''.join(x if i%2 else plain(x) for i,x in enumerate(re.split(r'(\$[^$]+\$)',s)))

header=r"""
\documentclass[11pt,oneside,openany,numbers=noenddot,a4paper]{scrbook}
\usepackage[top=22mm,bottom=24mm,inner=25mm,outer=25mm]{geometry}
\usepackage{amsmath,amssymb,fontspec,unicode-math,graphicx,needspace,booktabs,tabularx,fancyvrb}
\usepackage[hidelinks,unicode,bookmarksopen=false]{hyperref}
\setmainfont{Noto Serif CJK JP}[ItalicFont={Noto Serif CJK JP}]
\setsansfont{Noto Sans CJK JP}
\setmonofont{DejaVu Sans Mono}[Scale=0.87]
\setmathfont{Latin Modern Math}
\setlength{\emergencystretch}{3em}
\setlength{\parindent}{1em}
\setlength{\parskip}{.18em}
\setlength{\headheight}{16pt}
\renewcommand{\contentsname}{目次}
\RedeclareSectionCommand[tocbeforeskip=.79em]{chapter}
\pdfstringdefDisableCommands{\def\textsubscript#1{#1}}
\BeforeStartingTOC[toc]{\small}
\setkomafont{chapterentry}{\sffamily\bfseries}
\setcounter{tocdepth}{0}
\setcounter{secnumdepth}{-2}
\raggedbottom
\clubpenalty=10000\widowpenalty=10000
\newcommand{\volchap}[2]{\clearpage\chapter*{#2}\phantomsection\label{#1}\addcontentsline{toc}{chapter}{#2}\markboth{#2}{#2}}
\newcommand{\volchaptwo}[3]{\clearpage\chapter*{#3}\phantomsection\label{#1}\addcontentsline{toc}{chapter}{#2}\markboth{#2}{#2}}
\newcommand{\volpart}[2]{\clearpage\thispagestyle{plain}\phantomsection\label{#1}\addcontentsline{toc}{part}{#2}\markboth{#2}{#2}\null\vspace{.065\textheight}\begin{center}\usekomafont{part}\sffamily\bfseries #2\end{center}\vspace{1em}}
\title{Pythonで学ぶベイズ最適化・能動学習}
\subtitle{第6巻　時系列・関数データのガウス過程と逐次意思決定\\第1版（rc3）}
\author{tanakako}\date{}
\hypersetup{pdftitle={第6巻　時系列・関数データのガウス過程と逐次意思決定},pdfauthor={tanakako}}
\begin{document}
\XeTeXlinebreaklocale "ja"\XeTeXlinebreakskip=0pt plus .36pt minus .32pt
\frontmatter
\maketitle
\renewcommand{\contentsname}{目次}
\makeatletter\renewcommand*{\@pnumwidth}{2.5em}\makeatother
\tableofcontents
\mainmatter
"""
def emit():
    yield header
    for key,name,part,nodes in content():
        j=str(int(key[-2:])) if key.startswith('chapter-') else ''
        if key in ('chapter-35','chapter-36'):
            display=plain(name).replace('実測演習　',r'実測演習\\')
            yield r'\volchaptwo{'+key+'}{'+plain(name)+'}{'+display+'}'
        else:
            yield ('\\volpart' if part=='part' else '\\volchap')+'{'+key+'}{'+plain(name)+'}'
        sec=eq=0
        for tag,*args in nodes:
            text=args[0]
            if tag=='p':
                if key=='appendix-d':
                    yield r'{\raggedright\noindent '+tex(text).replace('　／　',r'\par\noindent\small ').replace('、',r'、\space ')+r'\par\smallskip}'
                else:
                    yield tex(text).replace('、',r'、\allowbreak{}').replace(r'\_',r'\_\allowbreak{}')+r'\par'
            elif tag=='h':
                sec+=1
                if j and text.startswith('比較実験　'):
                    yield r'\Needspace{31\baselineskip}'
                if j and text==design[key[-2:]][0]:
                    yield r'\Needspace{20\baselineskip}'
                if j and text=='演習':
                    yield r'\Needspace{10\baselineskip}'
                if key=='appendix-b':
                    yield r'\Needspace{9\baselineskip}\phantomsection\label{answers-'+str(sec)+'}'
                level='subsection' if part=='part' or key in ('appendix-b','appendix-e') else 'section'
                yield r'\Needspace{5\baselineskip}'+'\\'+level+'*{'+(f'{j}.{sec}　' if j else '')+tex(text)+'}'
            elif tag=='block':
                desc, anchor=args[1:]
                yield (r'\par\smallskip\Needspace{4\baselineskip}\phantomsection\label{'+anchor+
                       r'}\noindent{\sffamily\bfseries '+tex(text)+r'}\par\nobreak\noindent '+
                       tex(desc).replace(r'\_',r'\_\allowbreak{}')+r'\par')
            elif tag=='proof':
                yield r'\Needspace{3\baselineskip}\noindent{\sffamily\bfseries 証明}　'+tex(text)+r'\par'
            elif tag=='entry':
                anchor=args[-1]
                yield r'\noindent\hyperref['+anchor+']{'+tex(text)+r'}\dotfill\pageref{'+anchor+r'}\par'
            elif tag=='eq':
                eq+=1
                yield r'\begin{equation*}'+text+r'\tag{'+j+'.'+str(eq)+r'}\end{equation*}'
            elif tag=='code':
                lines=text.replace('# 平滑化も同じ初期分散にそろえる','# Same initial variance for smoothing').splitlines()
                yield r'\Needspace{8\baselineskip}\begin{Verbatim}[fontsize=\small,baselinestretch=1.0]'
                yield '\n'.join(x.split('  # 応答')[0] for x in lines)
                yield r'\end{Verbatim}'
            elif tag=='fig':
                yield r'\par\medskip\noindent\begin{minipage}{\linewidth}\centering\includegraphics[width=.92\linewidth]{figures/'+text+r'.png}\par\smallskip\raggedright\small '+tex(args[1])+r'\end{minipage}\par\medskip'
            elif tag=='table':
                tbl=args[1]
                spec='X'*len(tbl[0]) if part=='part' else 'l'+'r'*(len(tbl[0])-1)
                name0='tabularx' if part=='part' else 'tabular*'
                if part!='part':spec='@{\\extracolsep{\\fill}}'+spec
                yield r'\par\medskip\noindent\begin{minipage}{\linewidth}\small '+tex(text)+r'\par\smallskip\renewcommand{\arraystretch}{1.16}\begin{'+name0+r'}{\linewidth}{'+spec+r'}\toprule'
                for i,row in enumerate(tbl):
                    yield ' & '.join(plain(c) for c in row)+r'\\'+(r'\midrule' if i==0 else '')
                yield r'\bottomrule\end{'+name0+r'}\end{minipage}\par\medskip'
            elif tag=='links':
                yield r'\smallskip\noindent{\small\hyperref[answers-'+j+']{解答は付録B}　／　関連文献　'+ '、'.join(r'\hyperlink{ref'+str(k)+'}{['+str(k)+']}' for k in args[1])+'}'
            elif tag=='cite':
                auth,t,url,desc=args[1:]
                yield r'\Needspace{5\baselineskip}\noindent\hypertarget{ref'+str(text)+'}{['+str(text)+']} '+plain(auth)+'　'+r'\href{'+url+'}{'+plain(t)+r'}\par '+tex(desc)+r'\par\medskip'
    yield r'\end{document}'
def build(out):
    tmp=out.parent/'.typeset-vol6'
    tmp.mkdir(parents=True,exist_ok=True)
    path=tmp/'volume06.tex'
    path.write_text(re.sub(r'\{\\rm ([^{}]+)\}',r'{\\mathrm{\1}}','\n'.join(emit()))+'\n',encoding='utf8')
    for i in range(3):
        with (tmp/f'pass{i}.txt').open('w') as f:
            subprocess.run(['xelatex',*(['-no-pdf'] if i<2 else []),'-interaction=nonstopmode','-halt-on-error','-output-directory='+str(tmp),str(path)],cwd=root,stdout=f,stderr=subprocess.STDOUT,check=True)
    shutil.copyfile(tmp/'volume06.pdf',out/(stem+'.pdf'))

if __name__=='__main__':
    build(Path(sys.argv[1]).resolve())
