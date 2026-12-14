"""Replay a test result and verify every saved action against the actual rendered observation."""
from feedback52 import *
from export_intercept import export

def run(root,key,teacher=False):
    data=root/'fresh52';out=root/'feedback52'
    source=data/'test_diagnostics' if teacher else out
    video=out/(('teacher_' if teacher else 'model_')+key)
    export(data,source/(key+'.npz'),video,allow_ground=not teacher,split='test')
    if teacher:return
    g,k=key.split('_')
    r=next(r for r in read(out/'evaluation.json') if r['mode']=='feedback' and r['group']==g and r['id']==int(k))
    model,bank=load(out/'feedback.pt')
    with np.load(video/('failure.npz' if r['ground'] else 'expert.npz')) as f:
        images,h,y=f['images'],f['proprio'],f['y']
    assert len(y)==len(r['choices'])
    for j,idx in enumerate(r['choices']):
        assert select(model,dict(images=images[j],proprio=h[j]))==idx
        np.testing.assert_array_equal(action(bank,idx,j)[[0,1,2,6]],y[j])
    cfg=read(video/'solver.json');cfg['selector']=r;save(video/'solver.json',cfg)
if __name__=='__main__':run(Path(sys.argv[1]),sys.argv[2],'--teacher' in sys.argv)
