"""Inspect all chapter pages, anchor targets and responsive layouts in Chromium."""
import os,sys
from pathlib import Path
from urllib.parse import urlsplit
from playwright.sync_api import sync_playwright

out=Path(sys.argv[1]).resolve()
pages=[out/'index.html',*sorted((out/'web').glob('*.html'))]
ids={}
links=[]
with sync_playwright() as w:
    b=w.chromium.launch(executable_path=os.getenv('CHROMIUM'),args=[
        '--no-sandbox','--disable-gpu','--no-zygote',
        '--disable-dev-shm-usage','--disable-software-rasterizer'])
    p=b.new_page()
    for f in pages:
        p.goto(f.as_uri())
        p.evaluate('async()=>{await document.fonts.ready}')
        assert p.evaluate('Array.from(document.images).every(x=>x.naturalWidth>0)'),f
        ids[f]=set(p.locator('[id]').evaluate_all('els=>els.map(el=>el.id)'))
        links.extend((f,u) for u in p.locator('a, link[rel=stylesheet]').evaluate_all('els=>els.map(el=>el.href)'))
        for width in [360,768,1200]:
            p.set_viewport_size(dict(width=width,height=850))
            size=p.evaluate('document.documentElement.scrollWidth')
            if size!=width: print('width',f,width,size,flush=True)
            if os.getenv('PREVIEW') and f.stem in ('chapter-19','chapter-31','chapter-36','index') and width!=768:
                p.screenshot(path=os.getenv('PREVIEW')+'/'+f.parent.name+f.stem+str(width)+'.png')
    b.close()
for f,url in links:
    t=urlsplit(url)
    if t.scheme!='file':continue
    path=Path(t.path)
    if path.is_dir():path=path/'index.html'
    assert path.is_file(),(f,path)
    if t.fragment:assert t.fragment in ids[path],(f,path,t.fragment)
print('checked',len(pages),'pages and',len(links),'links')
