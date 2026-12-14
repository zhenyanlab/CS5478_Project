from brake_intercept import solve
from export_intercept import export
from moving_dataset import *
def replay(job):
    root,f=job
    p=f.parent/'examples'/f.stem
    if not (p/'solver.json').exists():export(root,f,p)
    return f.stem,json.loads((p/'solver.json').read_text())['expert']

if __name__=='__main__':
    mode=sys.argv[1];root,out=map(Path,sys.argv[2:4])
    if mode=='search':
        out.mkdir();jobs=[]
        for p in sorted((root/'train').iterdir()):
            if not (p/'cases.json').exists():continue
            rows=json.loads((p/'cases.json').read_text())
            ready=sorted((r for r in rows if r['status']=='eligible'),key=lambda r:r['rank'])
            selected=ready[:3]
            if '--mixed' in sys.argv:
                selected=([r for r in ready if 'ball_mass_kg' in r['spec']][:4]+
                          [r for r in ready if 'ball_mass_kg' not in r['spec']][:2])
            for r in selected:jobs.append((root,out,p.name+'_'+str(r['id']),10,220))
        fn=solve
    else:
        (out/'examples').mkdir(exist_ok=True)
        jobs=[(root,f) for f in sorted(out.glob('*.npz'))];fn=replay
    assert jobs
    with mp.Pool(5,st.init,(mp.Lock(),)) as pool:
        rows=[]
        for r in pool.imap_unordered(fn,jobs):print(r,flush=True);rows.append(r)
    (out/(mode+'.summary.json')).write_text(json.dumps(rows,indent=2))
