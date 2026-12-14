"""Rebuild every verified success from pickup and export synchronized training windows."""
from export_intercept import export,Path,json,sys
import numpy as np

def build(root):
    wins=json.loads((root/'audit.json').read_text())['wins']
    output=root/'examples';output.mkdir(exist_ok=True)
    rows=[]
    for win in wins:
        key=win['key'];p=output/key
        if not p.exists():export(root,root/win['method']/(key+'.npz'),p)
        report=json.loads((p/'solver.json').read_text())['expert']
        assert report['hold_ms']>=12000 and not report['ground']
        assert report['no_ball_bilateral_steps']==6000 and report['speed']>.02
        with np.load(p/'expert.npz') as f:
            n=report['examples']
            assert f['images'].shape==(n,8,128,256,3) and f['proprio'].shape==(n,8,60)
            assert f['y'].shape==(n,4) and np.isfinite(f['y']).all()
        rows.append(dict(**win,**report))
    (output/'manifest.json').write_text(json.dumps(rows,indent=2))
    print('verified',len(rows),'windows',sum(r['examples'] for r in rows))
if __name__=='__main__':build(Path(sys.argv[1]))
