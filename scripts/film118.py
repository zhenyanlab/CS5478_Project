"""Physical replay from the same logged test. Show a consecutive run plus explicitly selected outcomes."""
import sys
from pathlib import Path
from film116 import movie,read,write,digest,render,f
def run(out,lib):
    sys.path.insert(0,lib)
    data=read(out/'results.json')
    assert data['model']==digest(out/'catch.pt') and data['summary']==f.summarize(data['rows'])
    def select(label):
        def category(m):return 'stable' if m['stable'] else 'lost' if m['active'] else 'invalid' if m['caught'] else 'miss'
        return [r['index'] for r in data['rows'] if r['eligible'] and category(r['model'])==label]
    keys=select('stable')[:3]+select('lost')[:1]+select('miss')[:1]
    ctx=render.create()
    try:
        movies=[movie(out,data,'replay-real-time',list(range(9)),False,ctx),
                movie(out,data,'replay-5x-slower',keys,True,ctx)]
    finally:ctx[1].close()
    write(out/'movies.json',movies);print(movies,flush=True)
if __name__=='__main__':run(Path(sys.argv[1]),sys.argv[2])
