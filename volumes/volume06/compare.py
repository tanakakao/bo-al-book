"""Run each comparison after the corresponding chapter experiment."""
import json
import sys
from pathlib import Path
from run import root, blocks, cells, re, plt

def comparisons():
    text = (root/'comparisons.txt').read_text(encoding='utf8').strip()
    for entry in re.split(r'\n(?=@)',text):
        header,code = entry.split('\n',1)
        n,title,*columns = header[1:].split('|')
        yield n,title,columns,code

def finish(columns):
    return f"""import pandas as pd
table = pd.DataFrame(np.array(rows,dtype=float),columns={columns!r})
assert np.isfinite(table.to_numpy()).all()
print(table.to_string(index=False,float_format=lambda x: format(x,'.6g')))"""

if __name__ == '__main__':
    base = {x[0]:x for x in blocks()}
    for n,title,columns,code in comparisons():
        if len(sys.argv)>1 and n not in sys.argv[1:]:
            continue
        print(n,title,flush=True)
        env = {}
        for snippet in (*cells(base[n]),code,finish(columns)):
            exec(snippet,env)
        table = env['table']
        payload = dict(columns=columns,rows=table.values.tolist())
        if 'pairs' in env:
            payload['pairs'] = env['pairs']
        (root/'results'/f'C{n}.json').write_text(
            json.dumps(payload,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
        plt.close('all')
