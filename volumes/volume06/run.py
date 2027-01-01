import re
from pathlib import Path
import sys,json,traceback,os
os.environ["MPLBACKEND"]="Agg"
import matplotlib.pyplot as plt
root=Path(__file__).resolve().parent
def blocks():
    for part in re.split(r"\n(?=@)", (root/"examples.txt").read_text(encoding="utf8").strip()):
        header,code=part.split('\n',1)
        n,title,xlabel,ylabel,quantity=header.strip('@').split('|')
        yield n,title,xlabel,ylabel,quantity,code.strip()

def cells(x):
    n,title,xlabel,ylabel,quantity,code=x
    pre=(root/'common.py').read_text(encoding='utf8')
    end=f"""ax.set(xlabel={xlabel!r}, ylabel={ylabel!r})
if ax.get_legend_handles_labels()[0]:
    ax.legend(fontsize=8,frameon=False)
value = float(result.detach() if torch.is_tensor(result) else result)
assert np.isfinite(value)
print({quantity!r}, format(value,'.6g'))
plt.show()"""
    return pre,code,end

if __name__=="__main__":
    for x in blocks():
        n=x[0]
        if len(sys.argv)>1 and n not in sys.argv[1:]: continue
        ns={}
        try:
            print(n,end=" ",flush=True)
            for code in cells(x):exec(code,ns)
            ns['fig'].savefig(root/'figures'/f'{n}.png',dpi=155)
            (root/'results'/f'{n}.json').write_text(json.dumps(dict(value=ns['value'],details=ns.get('details',{})),indent=2)+'\n')
        except Exception:
            traceback.print_exc()
            sys.exit(1)
        finally:plt.close('all')
