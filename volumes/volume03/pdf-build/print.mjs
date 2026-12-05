import chromium from '@sparticuz/chromium';
import puppeteer from 'puppeteer-core';
import {pathToFileURL} from 'node:url';
import fs from 'node:fs';
import path from 'node:path';
const root=path.resolve(process.argv[2]);
const browser=await puppeteer.launch({executablePath:await chromium.executablePath(),args:chromium.args,headless:true,pipe:true});
try{
  const p=await browser.newPage();
  await p.setViewport({width:620,height:1040});
  await p.emulateMediaType('print');
  await p.goto(pathToFileURL(path.join(root,'print.html')).href);
  await p.evaluate(async()=>{await document.fonts.ready;await Promise.all([...document.images].map(x=>x.decode()));});
  const checks=await p.evaluate(()=>{
    const missing=[...document.querySelectorAll('a[href^="#"]')].filter(a=>!document.getElementById(decodeURIComponent(a.hash.slice(1))));
    const overflow=[...document.querySelectorAll('.katex-display')].filter(e=>e.scrollWidth>e.clientWidth+3);
    return {formulae:document.querySelectorAll('.katex').length, pictures:document.images.length,
            missing:missing.map(x=>x.hash),overflow:overflow.map(x=>x.textContent.slice(0,90))};
  });
  console.log(JSON.stringify(checks));
  if(checks.missing.length||checks.overflow.length||checks.formulae<=736||checks.pictures!==20)throw Error('Print check failed');
  await p.pdf({path:path.join(root,'pages/volume03.pdf'),printBackground:true,preferCSSPageSize:true,
    outline:true,tagged:true});
}finally{await browser.close();}
