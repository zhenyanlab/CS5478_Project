"""Joint pursuit and post-contact imitation. No extra model, sensor or phase flag."""
from pathlib import Path
import sys,time,io,zipfile,csv
root=Path(__file__).resolve().parent.parent
sys.path[:0]=[str(Path.cwd()),str(Path.cwd()/'scripts'),str(root/'round110'),str(root/'joint105'),str(root/'check104'),str(root/'stable103')]
from joint105 import Joint,torch,np,F,export,digest,read,write,error,window_indices
H=10

def layout(lengths):
    ns=np.asarray(lengths,int)
    if not len(ns) or (ns<1).any():raise ValueError('invalid pursuit lengths')
    lengths=ns+H
    tick=np.concatenate([np.arange(n) for n in lengths])
    chase=np.repeat(ns,lengths)
    phase=tick-chase
    # Equal weight per trajectory, 65% pursuit and 35% stabilization.
    # The first two corrections after contact each weigh twice as much.
    w=np.where(phase<0,.65/chase,.35*np.where(phase<2,2.,1.)/(H+2))
    return window_indices(lengths),tick,phase,w/w.mean()

def objective(y,u,phase):
    chase=error(y,u,phase>=-2)
    hold=F.smooth_l1_loss(y[:,:3].tanh(),u[:,:3],beta=.12,reduction='none').mean(-1)
    jaw=F.softplus(-y[:,3])
    return torch.where(phase<0,chase,3*hold+jaw)

def loadset(out):
    src=out.parent/'round110'
    with (src/'index.csv').open(encoding='utf-8-sig') as f:rows=list(csv.reader(f))[1:]
    assert len(rows)==10037 and read(src/'fit.json')['index']==digest(src/'index.csv')
    ns=[int(r[8]) for r in rows];N=sum(ns)+(7+H)*len(ns)
    rgb=torch.empty((N,3,64,64),device='cuda',dtype=torch.int16)
    x=np.empty((N,54),np.float32);u=np.empty((N-7*len(ns),4),np.float32)
    a=b=seen=offgrid=0
    with zipfile.ZipFile(src/'local.zip') as orig,zipfile.ZipFile(out/'local.zip') as held:
        for k in [10001,10026,*range(10038,20038,25)]:
            file=f'{k}.npz'
            one,two=((io.BytesIO(orig.read(file)),io.BytesIO(held.read(file))) if 10038<=k<14038
                     else (src/'prepared'/file,out/'parts'/file))
            with np.load(one) as p,np.load(two) as q:
                assert np.all(p['gap']>=1) and np.array_equal(p['ids'],q['ids'])
                new,obs,act,wait,sha=q['rgb'],q['x'],q['u'],q['wait'],q['sha']
                px,pu,ps,ph=p['obs'],p['u'],p['sums'],p['sha']
                assert new.shape==(len(wait),H,3,64,64) and new.dtype==np.int16 and new.max()<=4080 and new.min()>=0
                assert np.all(act[:,:,3]==1) and np.all(act[:,0,:3]==0)
                offgrid+=int((wait>0).sum());m=l=0;block=[]
                for j,key in enumerate(p['ids']):
                    r=rows[seen];n=ns[seen];seen+=1
                    assert str(key+109000000)==r[0] and sha[j]==r[23] and ph[j]==r[24] and 0<=wait[j]==20*n-int(r[7])<20
                    block.extend([ps[m:m+n+7],new[j]])
                    x[a:a+n+7]=px[m:m+n+7];x[a+n+7:a+n+7+H]=obs[j]
                    u[b:b+n]=pu[l:l+n];u[b+n:b+n+H]=act[j]
                    m+=n+7;l+=n;a+=n+7+H;b+=n+H
                assert m==len(ps) and l==len(pu)
                pack=np.concatenate(block)
                rgb[a-len(pack):a].copy_(torch.from_numpy(pack))
    assert a==N and b==len(u) and seen==len(ns) and offgrid==8636
    ix,tick,phase,w=layout(ns)
    assert np.isfinite(x).all() and np.isfinite(u).all()
    np.testing.assert_allclose(x[ix[tick>0,-1]][:,[27,28,29,33]],u[np.flatnonzero(tick>0)-1],atol=1e-6)
    assert (phase<0).sum()==56927 and (phase>=0).sum()==100370
    return rgb,*[torch.from_numpy(d).cuda() for d in (x,u,ix,tick,phase,w.astype(np.float32))],ns

def train(out):
    t=time.time();seed=1111215;torch.manual_seed(seed);torch.set_num_threads(2)
    src=out.parent/'round110';base=src/'catch.pt'
    assert digest(base)==read(src/'fit.json')['weights']
    net=Joint()
    ref=torch.jit.load(str(base),map_location='cpu').state_dict()
    net.load_state_dict(ref);net.cuda().eval()
    rgb,x,u,ix,tick,phase,w,ns=loadset(out)
    print('data',len(ns),len(rgb),len(u),torch.cuda.get_device_name(0),flush=True)
    def forward(b):
        unique,inv=torch.unique(ix[b],return_inverse=True)
        marks=net.vision.marks(rgb[unique].float()/4080.)
        return net.decisions(marks[inv],x[ix[b]],tick[b])
    @torch.no_grad()
    def metric():
        y=torch.cat([forward(b) for b in torch.arange(len(u),device='cuda').split(128)])
        assert torch.isfinite(y).all()
        err=objective(y,u,phase)
        moves=(y[:,:3].tanh()-u[:,:3]).abs().mean(1)
        match=((y[:,3]>=0)==(u[:,3]>0)).float()
        return dict(loss=float((w*err).mean()),**{k:dict(xyz=float(moves[m].mean()),jaw=float(match[m].mean()),loss=float(err[m].mean())) for k,m in [('chase',phase<0),('hold',phase>=0),('first',phase==0)]})
    before=metric();print('before',before,flush=True)
    parts=[net.vision.detector,net.vision.motion,net.head]
    opt=torch.optim.AdamW([dict(params=p.parameters(),lr=lr) for p,lr in zip(parts,[1.e-5,3.e-5,9.e-5])],weight_decay=.01)
    order=np.random.default_rng(seed).permutation(len(ns))
    bounds=np.cumsum([0,*(np.array(ns)+H)]);cnt=0
    for i in range(0,len(ns),12):
        b=torch.as_tensor(np.concatenate([np.arange(bounds[j],bounds[j+1]) for j in order[i:i+12]]),device='cuda')
        cnt+=len(b)
        loss=(objective(forward(b),u[b],phase[b])*w[b]).mean()
        opt.zero_grad(set_to_none=True);loss.backward()
        if not i:
            grad=[float(sum(q.grad.square().sum() for q in p.parameters()).sqrt()) for p in parts]
            assert min(grad)>0 and np.isfinite(grad).all()
        torch.nn.utils.clip_grad_norm_(net.parameters(),2.,error_if_nonfinite=True);opt.step()
        if i%2400==0:print(i,cnt,round(time.time()-t,1),flush=True)
    after=metric();print('after',after,flush=True)
    assert cnt==len(u) and all(not torch.equal(v.detach().cpu(),ref[k]) for k,v in net.named_parameters())
    with np.load(src/'example.npz') as e:sample=tuple(torch.from_numpy(e[k]) for k in ('rgb','state','step'))
    export(net,sample,out/'catch.pt')
    meta=dict(epochs=1,seed=seed,source=digest(base),weights=digest(out/'catch.pt'),trajectories=len(ns),windows=cnt,
              chase=sum(ns),hold=len(ns)*H,off_grid=8636,grad=grad,before=before,after=after,seconds=round(time.time()-t,1))
    write(out/'fit.json',meta)
    print('done',meta['weights'],meta['seconds'],flush=True)
if __name__=='__main__':train(Path(sys.argv[1]))
