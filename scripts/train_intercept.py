"""Single demonstration pilot. Report training-scene reproduction separately."""
from train_moving import cases,rollout,load_cylinder_fusion_policy,VERSION,st,Path,np,torch,json,sys

def run(root,demo,out):
    out.mkdir();torch.manual_seed(46);torch.set_num_threads(1)
    report=json.loads((demo/'solver.json').read_text())['expert']
    assert report['group']%4 and not report['ground'] and report['hold_ms']>=12000
    def data(path):
        with np.load(path) as z:return [torch.as_tensor(z[k],device='cuda') for k in ('images','proprio','y')]
    positive=data(demo/'expert.npz')
    replay=[torch.cat(v) for v in zip(*(data(p) for p in sorted((root/'labels').glob('*.npz'))))]
    model=load_cylinder_fusion_policy(root/'pilot/candidate.pt','cuda')[0]
    model.train();opt=torch.optim.AdamW(model.parameters(),lr=3e-5);curve=[]
    for step in range(160):
        idx=torch.randint(len(replay[2]),(17,),device='cuda')
        x,h,y=[torch.cat((a,b[idx])) for a,b in zip(positive,replay)]
        opt.zero_grad();loss=(model(x,h)-y.float()).square().mean()
        if not torch.isfinite(loss):raise ValueError('nonfinite')
        loss.backward();opt.step();curve.append(loss.item())
    torch.save(dict(version=VERSION,model=model.state_dict(),demo=report,steps=len(curve)),out/'candidate.pt')
    (out/'loss.json').write_text(json.dumps(curve))
    pred=load_cylinder_fusion_policy(out/'candidate.pt','cuda')[1]
    base=st.base=st.make_cylinder_sim()[0]
    own=[(p,r) for p,r in cases(root,'train') if int(p.name)==report['group'] and r['id']==report['id']]
    assert len(own)==1
    rows=[]
    for p,r in own+list(cases(root,'test')):
        result,_=rollout(base,p,r,pred)
        rows.append(dict(split=p.parent.name,group=p.name,id=r['id'],**result))
        print(rows[-1],flush=True)
    (out/'evaluation.json').write_text(json.dumps(rows,indent=2))
if __name__=='__main__':run(*map(Path,sys.argv[1:4]))
