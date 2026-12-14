from feedback52 import *
from export_intercept import export
def replay(root,key):
    data=root/'fresh52';out=root/'feedback52';model,bank=load(root/'selector49/selector.pt')
    p,r=next((p,r) for p,r in jobs(data) if p.name+'_'+str(r['id'])==key)
    st.base=st.make_cylinder_sim()[0]
    row,actions,m=run(p,r,model,bank,'old')
    assert row['caught']
    dest=out/('old_'+key);solution=out/'old_actions';solution.mkdir(exist_ok=True)
    f=solution/(key+'.npz');np.savez_compressed(f,actions=actions,post=m.rows,opening=10)
    export(data,f,dest,split='test')
    with np.load(dest/'expert.npz') as z:
        assert select(model,dict(images=z['images'][0],proprio=z['proprio'][0]))==row['choices'][0]
    cfg=read(dest/'solver.json');cfg['selector']=row;save(dest/'solver.json',cfg)
if __name__=='__main__':replay(Path(sys.argv[1]),sys.argv[2])
