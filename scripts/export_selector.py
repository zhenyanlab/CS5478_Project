"""Re-run the learned selector and independently verify its decision on the exported camera window."""
from train_selector import *
from impact_intercept import restore
from moving_dataset import fork
from export_intercept import export

def run(root,key,dataset='wide49'):
    out=root/('selector49' if dataset=='wide49' else dataset)/key;out.mkdir()
    g,k=key.split('_');p=root/dataset/'train'/g
    r=json.loads((p/'cases.json').read_text())[int(k)]
    model,bank=load_bank(root/'selector49/selector.pt')
    st.base=st.make_cylinder_sim()[0]
    result=evaluate(p,r,model,bank)
    assert result['caught'] or result['ground']
    item=next(b for b in bank if b['key']==result['selected'])
    y=item['y'].numpy()
    def act(s,j):
        a=hold_action(1)
        if j<len(y):a[[0,1,2,6]]=y[j]
        return a
    s=restore(p,r)
    with recovery_opening(10):ok,actions,m=rescue(fork(s),act)
    assert ok==result['caught']
    solution=out/(key+'.npz')
    np.savez_compressed(solution,actions=actions,post=m.rows,opening=10)
    video=out/'video'
    export(root/dataset,solution,video,allow_ground=not ok)
    with np.load(video/('expert.npz' if ok else 'failure.npz')) as f,torch.no_grad():
        idx=int(model(*[torch.as_tensor(f[k][0],device='cuda')[None] for k in ('images','proprio')]).argmax())
    assert bank[idx]['key']==result['selected']
    cfg=json.loads((video/'solver.json').read_text());cfg['selector']=result
    (video/'solver.json').write_text(json.dumps(cfg,indent=2))
    print(result)
if __name__=='__main__':run(Path(sys.argv[1]),*sys.argv[2:])
