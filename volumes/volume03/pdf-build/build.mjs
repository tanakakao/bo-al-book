import katex from 'katex';
import fs from 'node:fs';
import path from 'node:path';
import {spawnSync} from 'node:child_process';
const [source, output, printable] = process.argv.slice(2);
const outputFormat = printable ? 'print' : 'web';
const base = path.dirname(source);
const dist = new URL('./node_modules/katex/dist/',import.meta.url);
const pandoc = (args,input) => {
  const r=spawnSync('pandoc',args,{input,encoding:'utf8',maxBuffer:64*1024*1024});
  if(r.status!==0) throw Error(r.stderr);
  if(r.stderr.trim()) console.error(r.stderr.trim());
  return r.stdout;
};
const doc=JSON.parse(pandoc(['-f','markdown+tex_math_dollars+raw_html-implicit_figures','-t','json'],fs.readFileSync(source,'utf8')));
let formulae=0, pictures=0;
function visit(node) {
  if(Array.isArray(node)) {node.forEach(visit);return;}
  if(!node || typeof node!=='object')return;
  if(node.t==='Math'){
    formulae++;
    const display=node.c[0].t==='DisplayMath';
    const rendered=katex.renderToString(node.c[1],{displayMode:display,throwOnError:true,strict:'error',trust:false});
    node.t='RawInline';
    node.c=['html',rendered];
  } else if(node.t==='Image'){
    const target=node.c[2][0];
    pictures++;
    node.c[2][0]='data:image/png;base64,'+fs.readFileSync(path.join(base,target)).toString('base64');
  } else if(node.t==='Link'){
    const target=node.c[2][0];
    if(target.startsWith('../notebooks/')) node.c[2][0]=printable?'#notebook-materials':target.slice(3);
  } else {
    Object.values(node).forEach(visit);
  }
}
const blockList=[];
for(let i=0;i<doc.blocks.length;i++){
  const item=doc.blocks[i];
  if(item.t==='RawBlock'&&item.c[0]==='html'){
    const match=item.c[1].match(/^<a id="([^"]+)"><\/a>\s*$/);
    if(match&&doc.blocks[i+1]?.t==='Header'){
      doc.blocks[i+1].c[1][0]=match[1];
      continue;
    }
  }
  if(item.t==='Header'&&item.c[0]===2&&item.c[2][0]?.c?.startsWith('第')&&item.c[2][0].c.includes('部')){
    item.c[1][1].push('book-part');
  }
  if(item.t==='Para'&&item.c[0]?.t==='Image'){
    const next=doc.blocks[i+1];
    if(next?.t==='Para'&&next.c[0]?.c?.startsWith('図')){
      blockList.push({t:'Div',c:[['',['figure-with-caption'],[]],[item,next]]});
      i++;
      continue;
    }
  }
  blockList.push(item);
}
doc.blocks=blockList;
visit(doc);
let body=pandoc(['-f','json','-t','html5','--wrap=none'],JSON.stringify(doc));
body=body.replace(/<table(?:\s[^>]*|)>[\s\S]*?<\/table>/g,'<div class="table-wrap">$&</div>');
body=body.replace(/<td([^>]*)>([+−-]?[\d,.]+(?:\s*\/\s*[\d,]+)?%?)<\/td>/g,
  (all, attrs, value)=>'<td'+attrs+' class="numerical">'+value+'</td>');
const sty=fs.readFileSync(new URL('./book.css',import.meta.url),'utf8');
const kcss=fs.readFileSync(new URL('katex.min.css',dist),'utf8').replace(
  /src:url\((fonts\/[^)]+\.woff2)\) format\("woff2"\)[^;}]*/g,
  (_,url)=>'src:url(data:font/woff2;base64,'+fs.readFileSync(new URL(url,dist)).toString('base64')+') format("woff2")',
);
if(kcss.includes('url(fonts/')) throw Error('Unembedded font asset');
const intro=body.search(/<h2 id="はじめに">/);
if(intro<0) throw Error("Introduction heading is missing");
const chapterTable=body.slice(0,intro).match(/<div class="table-wrap"><table>[\s\S]*?<\/table><\/div>/)?.[0]??'';
body=body.slice(intro);
body=body.replace(/(<a id="ch-14"><\/a>[\s\S]*?)(<h2[^>]*>第V部 )/,'<section class="compact-chapter">$1</section>$2');
const pageNumbers=process.env.VOLUME03_FOLIO_FILE ? JSON.parse(fs.readFileSync(process.env.VOLUME03_FOLIO_FILE,'utf8')) : {};
const tocMatches=[...body.matchAll(/<h([23])([^>]*)>([^<]+)<\/h[23]>/g)];
const entries=tocMatches.flatMap(([,level,attrs,title])=>{
  const id=attrs.match(/id="([^"]+)"/)?.[1];
  const chapter=title.match(/^第(\d+)章 /);
  return level==='2'&&id ? [[level,id,title]] : chapter&&!id?.startsWith('第') ? [] : chapter ? [[level,'ch-'+chapter[1],title]] : [];
}).filter(([level,id],i,all)=>all.findIndex(x=>x[1]===id)===i);
const toc='<section class="print-toc"><h2>目次</h2><ul>'+entries.map(([level,id,title])=>{
  const folio='<span class="folio">'+(pageNumbers[id]??'')+'</span>';
  return '<li '+(level==='3'?'style="padding-left:1rem"':'')+'><a href="#'+id+'">'+(level==='2'?'<strong>'+title+'</strong>':title)+'</a>'+folio+'</li>';
}).join('')+'</ul></section>';
const cover='<header class="book-cover"><h1>Pythonで学ぶベイズ最適化と能動学習</h1><p class="subtitle">第3巻　ベイズ最適化の理論と実装</p><p class="metadata">田中 彬裕</p><p class="metadata">2026年12月5日</p></header>';
const lab='<section id="notebook-materials"><h2>Notebookとデータ</h2><p>本書の実習番号 N01〜N23 は、配布教材 volume03-notebooks.zip 内の Notebook に対応しています。</p>'+chapterTable+'</section>';
const html='<!doctype html><html lang="ja"><head><meta charset="UTF-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>ベイズ最適化の理論と実装 | 第3巻</title><style>'+kcss+'\n'+sty+'</style></head><body class="print-version"><main>'+cover+toc+body+lab+'</main></body></html>';
fs.writeFileSync(output,html);
console.log(JSON.stringify({format:outputFormat,formulae,pictures,toc:entries.length}));
