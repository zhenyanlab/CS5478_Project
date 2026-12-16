"""PPO fine tuning against a binary one-second physical outcome, without a critic."""
from pathlib import Path
import os,sys,json,hashlib,time
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
here=Path(__file__).resolve().parent
sys.path[:0]=[str(here),str(here.parent/'fine120'/'probe')]
from train123 import NativePolicy,torch,F,np,digest
from train118 import export
import eval123
from eval123 import e
import generate109 as g
from stream123 import StreamingSensor,RollingFrames

BASE_HASH='ff87162daa168b34ecd964c78d8d9b98340e08ee8c2061a053865bbe11b9ca18'
SEED=712701
SIGMA=[.032,.032,.018,.016,.016,.016]
TEMP=.55
BATCH=32

def read(p):return json.loads(p.read_bytes())
def write(p,data):
    part=p.with_suffix('.part')
    part.write_text(json.dumps(data,allow_nan=False,indent=2),encoding='utf-8')
    part.replace(p)

def select(plan):
    valid=set(plan['validation'])
    ids=[109000000+k+i for k,side,_ in plan['batches'] if side=='prepared' for i in range(25)
         if 109000000+k+i not in valid]
    assert len(ids)>=1056 and len(set(ids))==len(ids)
    return np.random.default_rng(SEED).permutation(ids).tolist()

def restore(root,ident):
    # Recreate only the transport up to complete loss. Never read expert chase commands.
    key=ident-109000000
    path=root/('wrist114' if key<115001 else 'forecast115')/'raw'/f'{key}.npz'
    with np.load(path) as z:
        x,R,warm,ap,spec,t,h,sha,pre=[z[k] for k in ('x','R','warm','ap','spec','t','h','state_sha','pre')]
    s=g.restore(x,R);t=int(t);h=int(h)
    snaps={};now=-10*len(warm)
    def step(b):
        nonlocal now
        now+=1
        if now<=t and now>=t-70 and (t-now)%10==0:snaps[now]=g.fork(b),u.copy()
    for u in warm:g.st.step_legal(s,u,after_substep=step)
    assert now==0
    g.st.launch_ball(s,**json.loads(str(spec)))
    assert abs(s.model.body_mass[s.ball_body]-.08)<1e-10 and 0<h<t
    for u in ap:
        assert u[6]>.999
        g.st.step_legal(s,u,after_substep=step)
        if now>=t:break
    assert len(snaps)==8
    b=snaps[t][0]
    assert hashlib.sha256(np.r_[b.data.qpos,b.data.qvel].tobytes()).hexdigest()==str(sha)
    ct=pre[-t:]
    assert ct[h-1,2] and not ct[t-1,0] and not ct[:,1].any()
    return snaps,t,dict(contacts=ct),str(sha)

def log_prob(mean,logit,draw,sigma):
    # Gaussian before actuator bounds and a Bernoulli for grip. Optimise likelihood
    # of the original samples, never the clipped/executed values.
    return -.5*((draw[:,:6]-mean)/sigma).square().sum(1)+F.logsigmoid(draw[:,6]*logit)

def command(draw):
    motion=draw[:,:3].clamp(-1,1)
    turn=draw[:,3:6]
    turn=turn/(turn.norm(dim=1,keepdim=True)/.55).clamp_min(1.)
    return torch.cat((motion,turn,draw[:,6:7]),1)

def binary_reward(stat,arr):
    if not stat['stable']:return 0
    assert stat['active'] and stat['free_ms']>=20 and stat['gap_mm']>=1
    c=arr['model_hold']
    assert c.shape==(501,4) and c[:,3].all() and not c[:,1].any()
    return 1

def advantage(rewards):
    assert len(rewards)>1
    return (rewards-rewards.mean())*(len(rewards)/(len(rewards)-1))

def within_release(values,size):
    if size<2 or values.numel()%size:raise ValueError('Incomplete release group')
    groups=values.reshape(-1,size)
    return ((groups-groups.mean(1,keepdim=True))*(size/(size-1))).flatten()

class Actor:
    def __init__(self,net,device):
        self.net=net;self.device=device;self.sigma=torch.tensor(SIGMA,device=device)
        self.ring=RollingFrames(device)
        self.trace=[]
    def policy(self,lo,hi,state,k):
        marks,crop=self.net.frames(lo.flatten(0,1).float()/255.,hi.flatten(0,1).float()/255.)
        mu,jaw,_=self.net.decide(marks.reshape(-1,8,8),crop.reshape(-1,8,40),state,k)
        return mu,jaw/TEMP
    @torch.no_grad()
    def __call__(self,images,state,k):
        rgb=self.ring(images)
        obs=torch.from_numpy(state)[None].to(self.device)
        tick=torch.tensor([k],device=self.device)
        lo,hi=self.net.extract(rgb,obs)
        lo=(lo*255).round().byte()[None]
        hi=(hi*255).round().byte()[None]
        mu,logit=self.policy(lo,hi,obs,tick)
        draw=torch.cat((mu+self.sigma*torch.randn_like(mu),
                        (torch.bernoulli(logit.sigmoid())*2-1)[:,None]),1)
        self.trace.append((lo,hi,obs,tick,mu,logit,draw))
        return command(draw)[0].cpu().numpy().copy()

def surrogate(mu,logit,old_mu,old_logit,draw,sigma,adv):
    change=log_prob(mu,logit,draw,sigma)-log_prob(old_mu,old_logit,draw,sigma)
    ratio=change.clamp(-10,10).exp()
    clipped=torch.minimum(adv*ratio,adv*ratio.clamp(.85,1.15))
    # KL only constrains update size. No geometry or shaping reward.
    kl=.5*((mu-old_mu)/sigma).square().sum(1)
    kl+=F.softplus(logit)-F.softplus(old_logit)-old_logit.sigmoid()*(logit-old_logit)
    return -clipped+.015*kl,kl

def update(actor,opt,returns,lengths,*,group_size=None):
    net=actor.net;dev=actor.device
    values=torch.tensor(returns,dtype=torch.float32,device=dev)
    if group_size is None:
        a=advantage(values)
    else:
        a=within_release(values,group_size)
    adv=a.repeat_interleave(torch.tensor(lengths,device=dev))
    assert len(adv)==len(actor.trace)
    if not a.any():return dict(updated=False)
    size=48 if group_size is None else 16
    chunks=[tuple(torch.cat(v) for v in zip(*actor.trace[i:i+size])) for i in range(0,len(adv),size)]
    actor.trace.clear()
    def objective(back):
        start=0;sumkl=total=0.
        for lo,hi,obs,tick,m,j,draw in chunks:
            mean,logit=actor.policy(lo,hi,obs,tick)
            v,kl=surrogate(mean,logit,m,j,draw,actor.sigma,adv[start:start+len(m)])
            valid=adv[start:start+len(m)]!=0
            loss=(v*valid).sum()/len(returns)
            if back:loss.backward()
            sumkl+=kl.detach().sum();total+=loss.detach()
            start+=len(m)
        return float(total),float(sumkl/len(adv))
    count=0
    for _ in range(2):
        opt.zero_grad(set_to_none=True)
        loss,kl=objective(True)
        if count==0:
            assert abs(kl)<1e-4,kl
            grads={k:float(v.weight.grad.norm()) for k,v in
                   [('vision',net.vision.detector[0]),('native',net.native[0]),('temporal',net.fuse.blocks[0].out),('action',net.adjust)]}
            assert min(grads.values())>0 and np.isfinite(list(grads.values())).all()
        if kl>.025:break
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        opt.step();count+=1
    with torch.no_grad():after,k=objective(False)
    assert np.isfinite([after,k]).all()
    return dict(updated=True,steps=count,kl=k,grads=grads)

def run(root,pilot=False):
    tm=time.time();torch.manual_seed(SEED);torch.set_num_threads(1)
    source=root/'native16/catch.pt';plan=root/'forecast115/plan.json'
    assert digest(source)==BASE_HASH and read(root/'native16/fit.json')['plan']==digest(plan)
    dest=root/'reinforce127'
    if pilot:dest=dest/'pilot'
    if (dest/'catch.pt').exists() or (dest/'fit.json').exists():raise FileExistsError(dest)
    dest.mkdir(parents=True,exist_ok=True)
    ids=select(read(plan))
    ids=ids[:BATCH] if pilot else ids[BATCH:BATCH+1024]
    e.sim.init(e.f.mp.Lock())
    e.sim.Sensor=StreamingSensor
    net=NativePolicy().eval()
    with source.open('rb') as f:
        net.load_state_dict(torch.jit.load(f,map_location='cpu').state_dict(),strict=True)
    net.cuda()
    actor=Actor(net,'cuda');e.sim.model=actor
    groups={}
    for name,p in net.named_parameters():
        lr=2.e-7 if name.startswith('vision.') else 6.e-7 if name.startswith('fuse.') else 2.e-6
        groups.setdefault(lr,[]).append(p)
    opt=torch.optim.AdamW([dict(params=g,lr=lr) for lr,g in groups.items()],weight_decay=0.)
    logs=[];outcomes=[];seen=set()
    try:
        for batch in range(len(ids)//BATCH):
            actor.trace.clear();returns=[];lengths=[]
            for ident in ids[batch*BATCH:(batch+1)*BATCH]:
                snaps,t,arr,key=restore(root,ident)
                assert key not in seen
                seen.add(key)
                n=len(actor.trace)
                stat=e.closed_loop(snaps,t,arr)
                r=binary_reward(stat,arr)
                length=len(actor.trace)-n
                assert length==len(arr['model_times'])
                returns.append(r);lengths.append(length)
                outcomes.append(dict(id=ident,state_sha=key,reward=r,decisions=length,active=stat['active']))
            entry=update(actor,opt,returns,lengths)
            entry.update(batch=batch+1,won=sum(returns),decisions=sum(lengths),elapsed=round(time.time()-tm,2))
            logs.append(entry)
            print('PPO',batch+1,'of',len(ids)//BATCH,'reward',sum(returns),'KL',round(entry.get('kl',0),6),'sec',entry['elapsed'],flush=True)
            write(dest/'training.json',dict(history=logs,episodes=outcomes))
    finally:
        if e.sim.collector._renderer is not None:e.sim.collector._renderer.close()
    assert any(x['updated'] for x in logs)
    with np.load(root/'native123/example.npz') as z:sample=tuple(torch.from_numpy(z[k]) for k in ('rgb','state','step'))
    export(net,sample,dest/'catch.pt')
    assert digest(source)==BASE_HASH
    info=dict(run='reinforce127',algorithm='PPO',seed=SEED,source=BASE_HASH,plan=digest(plan),
              weights=digest(dest/'catch.pt'),episodes=len(outcomes),pilot=pilot,batches=len(logs),
              rewards=sum(x['reward'] for x in outcomes),decisions=sum(x['decisions'] for x in outcomes),
              training_sha=digest(dest/'training.json'),source_rgb=1024,layers=16,width=512,heads=8,
              sigma=SIGMA,temperature=TEMP,parameters=sum(x.numel() for x in net.parameters()),
              seconds=time.time()-tm,peak_mib=torch.cuda.max_memory_allocated()//2**20)
    assert info['weights']!=BASE_HASH
    write(dest/'fit.json',info);print(info,flush=True)
if __name__=='__main__':run(Path(sys.argv[1]),'--pilot' in sys.argv)
