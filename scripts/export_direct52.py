import os
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
from direct52 import *
from export_intercept import export

def verify(root,key):
    out=root/'direct52';data=root/'fresh52'
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    pred=load_direct(out/'direct.pt')
    p,r=next((p,r) for p,r in jobs(data) if p.name+'_'+str(r['id'])==key)
    st.base=st.make_cylinder_sim()[0]
    f=out/(key+'.npz')
    result,_=rollout(st.base,p,r,pred,opening=10,record_path=f)
    assert result['caught']
    video=out/('live_'+key)
    export(data,f,video,split='test',live=pred)
    with np.load(video/'expert.npz') as z:images,h,y=z['images'],z['proprio'],z['y']
    for j in range(len(y)):
        np.testing.assert_allclose(pred(dict(images=images[j],proprio=h[j])),y[j],atol=1e-6,rtol=0)
    cfg=read(video/'solver.json');cfg['selector']=dict(mode='direct',verified_predictions=len(y))
    save(video/'solver.json',cfg)
if __name__=='__main__':verify(Path(sys.argv[1]),sys.argv[2])
