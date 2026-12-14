"""Feasibility diagnostic only. Never include held-out solutions in training."""
from feedback52 import jobs,Path,sys
from brake_intercept import solve,mp,st,json
if __name__=='__main__':
    root=Path(sys.argv[1]);out=root/'test_diagnostics';out.mkdir()
    work=[(root,out,p.name+'_'+str(r['id']),10,100,'test') for p,r in jobs(root)]
    with mp.Pool(4,st.init,(mp.Lock(),)) as pool:
        rows=[]
        for r in pool.imap_unordered(solve,work):
            rows.append(r);print(r,flush=True)
    (out/'results.json').write_text(json.dumps(rows))
