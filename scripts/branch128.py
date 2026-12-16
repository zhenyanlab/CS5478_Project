"""Within-release PPO. Multiple interventions per *training* release, one scored test per fresh release."""
import os,sys,time,copy,traceback,hashlib
from pathlib import Path
from multiprocessing.connection import wait
from reinforce127 import (e,g,torch,F,np,Actor,NativePolicy,StreamingSensor,restore,select,read,write,
                          BASE_HASH,digest,export,command,update)
from native123 import xy
from PIL import Image

K=8
WORKERS=10
SEED=581128
NOISE=[.080,.080,.045,.040,.040,.040]
TEMPERATURE=.95
MULTIPLIER=4

def selected(plan,pilot):
    # Disjoint from the preceding PPO and smoke-test draws.
    ids=select(plan)[1056:]
    order=np.random.default_rng(SEED).permutation(ids).tolist()
    return order[:WORKERS] if pilot else order[WORKERS:WORKERS+1250]

def compress(frame,state):
    assert frame.shape==(1024,1024,3) and frame.dtype==np.uint8
    x,y=xy(state[None])[0]
    low=np.asarray(Image.fromarray(frame).reduce(16))
    return low,frame[y-48:y+48,x-48:x+48].copy(),state

def begin(snaps,t):
    sensor=StreamingSensor(camera=e.sim.FULL_ARM_CAMERA)
    sensor.renderer=e.sim.collector._renderer
    for j in range(t-70,t+1,10):
        b,u=snaps[j];s=g.fork(b)
        e.mujoco.mj_forward(s.model,s.data)
        sensor.capture(s,u)
        e.sim.collector._renderer=sensor.renderer
    check=sensor.features(record=False)
    frames=[compress(f,x) for f,x in zip(check['images'],check['proprio'])]
    return sensor,frames

def clone_sensor(original):
    sensor=copy.copy(original)
    sensor.hist=copy.deepcopy(original.hist)
    for name in ('frames','times','proprio','capture_ms'):
        setattr(sensor,name,getattr(original,name).copy())
    return sensor

def outcome(start,ct,t,act,meta=None):
    # Identical event tests and contact substeps as eval111. Stop training branches
    # early only when the uninterrupted 501-sample criterion has already failed.
    cmds,post=e.rollout(start,act)
    if meta is not None:meta['reach']=len(cmds)
    if not post[-1,3] or post[-1,1]:return 'miss'
    status=e.score(start,cmds,post,ct,t)
    if not status['active']:return 'invalid'
    b,held,gap=e.replay(start,cmds,post)
    if gap<1.:return 'invalid'
    def observe(s):held.append(e.fast_contact(s))
    def intact():return all(r[3] and not r[1] for r in held[:501])
    with e.recovery_opening(10):
        for j in range(e.HOLD):
            if not intact():return 'lost'
            g.st.step_legal(b,act(b,len(cmds)+j),after_substep=observe)
    anchor=b.data.xpos[b.ids.hand_body].copy()
    for _ in range(50-e.HOLD):
        if not intact():return 'lost'
        g.st.step_legal(b,e.carry(b,anchor),after_substep=observe)
    assert len(held)>=501
    return 'stable' if intact() else 'lost'

def worker(pipe,root,lock,single=False):
    try:
        e.sim.init(lock)
        while True:
            job=pipe.recv()
            if job is None:break
            ident,check=job
            snaps,t,arr,key=restore(root,ident)
            initial,first=begin(snaps,t)
            start,prev=snaps[t]
            outcomes=[];paths=[];jaws=[];first_actions=[]
            pivot=-1;reference={};probes=[]
            for sub in range(-1 if single else 0,K):
                sensor=clone_sensor(initial);actions=[]
                def act(b,j):
                    assert len(actions)==j
                    if j<pivot:
                        actions.append(prefix[j])
                        return prefix[j].copy()
                    if pivot>=0 and j==pivot:
                        assert pivot_state==hashlib.sha256(np.r_[b.data.qpos,b.data.qvel].tobytes()).hexdigest()
                        # Clone the actual reference observation, including camera history
                        # through the pivot, instead of rendering this frame again.
                        payload=[compress(sensor.frames[-1],sensor.proprio[-1])] if j else first
                    elif j:
                        sample=g.fork(b);e.mujoco.mj_forward(sample.model,sample.data)
                        sensor.capture(sample,actions[-1])
                        assert abs(sensor.times[-1]-start.data.time-.02*j)<1.e-8
                        payload=[compress(sensor.frames[-1],sensor.proprio[-1])]
                    else:payload=first
                    pipe.send(('frame',sub,j,payload,pivot))
                    u=pipe.recv();actions.append(u)
                    return u
                if sub==-1:
                    from step130 import intervention
                    raw_states=[];snapshots=[]
                    def reference_act(b,j):
                        u=act(b,j)
                        raw_states.append(hashlib.sha256(np.r_[b.data.qpos,b.data.qvel].tobytes()).hexdigest())
                        snapshots.append(clone_sensor(sensor))
                        return u
                    kind=outcome(start,arr['contacts'],t,reference_act,reference)
                    grip=''.join('C' if u[6]>0 else 'O' for u in actions)
                    pivot=intervention(ident,grip,reference['reach'])
                    pivot_state=raw_states[pivot]
                    prefix=actions[:pivot]
                    initial=snapshots[pivot]
                    reference.update(pivot=pivot,grip=grip,kind=kind,pivot_state=pivot_state,
                                     action=actions[pivot].tolist())
                    del snapshots
                    continue
                kind=outcome(start,arr['contacts'],t,act)
                if single:probes.append(actions[pivot].tolist())
                outcomes.append(kind)
                paths.append(hashlib.sha256(np.stack(actions).tobytes()).hexdigest())
                first_actions.append(actions[0].tolist())
                jaws.append(''.join('C' if u[6]>0 else 'O' for u in actions))
                if check:
                    # Re-run each smoke branch with the original evaluation code.
                    # Failed prefixes may use arbitrary legal continuation after failure.
                    e.sim.Sensor=StreamingSensor
                    e.sim.model=lambda rgb,obs,i:actions[min(i,len(actions)-1)]
                    ref=e.closed_loop(snaps,t,dict(contacts=arr['contacts']))
                    assert ref['stable']==(kind=='stable')
                assert hashlib.sha256(np.r_[start.data.qpos,start.data.qvel].tobytes()).hexdigest()==key
            assert len(set(paths))==K
            row=dict(id=ident,state_sha=key,kinds=outcomes,paths=paths,
                     first=first_actions,grip=jaws,rewards=[int(k=='stable') for k in outcomes])
            if single:row.update(reference=reference,probes=probes)
            pipe.send(('done',row))
    except Exception:
        pipe.send(('error',traceback.format_exc()))
    finally:
        if e.sim.collector._renderer is not None:e.sim.collector._renderer.close()
        pipe.close()

class GroupActor(Actor):
    def policy(self,lo,hi,state,k):
        # Keep detector batches and tensor layout identical during rollout and
        # gradient replay. A near-tie in the peak selector can otherwise flip.
        n=len(k)
        def fixed(x):
            if n<16:x=torch.cat((x,x[:1].expand(16-n,*x.shape[1:])))
            return x.flatten(0,1).contiguous(memory_format=torch.channels_last).float()/255.
        assert 1<=n<=16
        marks,crop=self.net.frames(fixed(lo),fixed(hi))
        marks=marks[:8*n];crop=crop[:8*n]
        mu,jaw,_=self.net.decide(marks.reshape(-1,8,8),crop.reshape(-1,8,40),state,k)
        return mu,jaw/TEMPERATURE

    @torch.no_grad()
    def batch(self,requests):
        frames=[r[1] for r in requests]
        lo,hi,obs=[torch.from_numpy(np.asarray([[f[i] for f in history] for history in frames])).cuda() for i in range(3)]
        lo=lo.permute(0,1,4,2,3);hi=hi.permute(0,1,4,2,3)
        tick=torch.tensor([r[0] for r in requests],device='cuda')
        mu,logit=self.policy(lo,hi,obs,tick)
        draw=torch.cat([mu+self.sigma*torch.randn_like(mu),(torch.bernoulli(logit.sigmoid())*2-1)[:,None]],1)
        if len(requests[0])==3:
            sample=torch.tensor([r[2] for r in requests],device='cuda')
            deterministic=torch.cat((mu,torch.where(logit>=0,1.,-1.)[:,None]),1)
            draw=torch.where(sample[:,None],draw,deterministic)
        data=(lo,hi,obs,tick,mu,logit,draw)
        return command(draw).cpu().numpy(),[tuple(v[i:i+1] for v in data) for i in range(len(requests))]

def gather(pipes,ids,actor,check,single=False):
    for p,i in zip(pipes,ids):p.send((i,check))
    histories={};traces={};finished={}
    live=list(pipes)
    while live:
        waiting=wait(live,timeout=180)
        if not waiting:raise TimeoutError('branch workers stalled')
        # Brief coalescing window for simultaneous graphics readbacks.
        time.sleep(.0006)
        waiting=[p for p in live if p.poll()]
        jobs=[];targets=[]
        for p in waiting:
            msg=p.recv()
            if msg[0]=='error':raise RuntimeError(msg[1])
            if msg[0]=='done':
                finished[p]=msg[1];live.remove(p)
                continue
            _,sub,j,new,pivot=msg
            key=(p,sub)
            if j==max(0,pivot):
                histories[key]=[];traces[key]=[]
                if pivot>0:
                    histories[key]=histories[p,'saved'][pivot-1]
                if sub==-1:histories[p,'saved']=[]
            assert len(traces[key])==j-max(0,pivot)
            histories[key]=(histories[key]+new)[-8:]
            if sub==-1:histories[p,'saved'].append(histories[key])
            assert len(histories[key])==8
            jobs.append((j,histories[key],j==pivot) if single else (j,histories[key]))
            targets.append(key)
        if jobs:
            actions,records=actor.batch(jobs)
            for key,a,rec in zip(targets,actions,records):
                traces[key].append(rec);key[0].send(a.copy())
    group=[finished[p] for p in pipes]
    lengths=[];rewards=[]
    for p,row in zip(pipes,group):
        pivot=row['reference']['pivot'] if single else 0
        initial=traces[p,-1][pivot] if single else traces[p,0][0]
        for j,path in enumerate(row['grip']):
            seq=traces[p,j]
            assert len(seq)+pivot==len(path)
            for k,(a,b) in enumerate(zip(initial[:4],seq[0][:4])):
                assert torch.equal(a,b),(row['id'],pivot,j,k,(a!=b).sum().item())
            if single:seq=seq[:1]
            actor.trace.extend(seq);lengths.append(len(seq));rewards.append(row['rewards'][j])
    return group,rewards,lengths

def run(root,pilot=False,*,name='branch128',parent='native16',expected=BASE_HASH,
        seed=SEED,release_ids=None,details=None,single=False):
    tm=time.time();torch.manual_seed(seed);torch.set_num_threads(1)
    plan=root/'forecast115/plan.json';source=root/parent/'catch.pt'
    dest=root/name
    if pilot:dest=dest/'pilot'
    dest.mkdir(parents=True,exist_ok=True)
    if any((dest/p).exists() for p in ('fit.json','catch.pt')):raise FileExistsError(dest)
    assert digest(source)==expected and read(root/parent/'fit.json')['plan']==digest(plan)
    ids=selected(read(plan),pilot) if release_ids is None else release_ids
    assert len(ids)==len(set(ids))>0 and len(ids)%WORKERS==0
    assert set(ids).isdisjoint(read(plan)['validation'])
    if pilot:assert len(ids)==WORKERS
    elif release_ids is None:assert len(ids)==1250
    net=NativePolicy().eval()
    with source.open('rb') as f:net.load_state_dict(torch.jit.load(f,map_location='cpu').state_dict(),strict=True)
    net.cuda()
    actor=GroupActor(net,'cuda');actor.sigma=torch.tensor(NOISE,device='cuda')
    group={}
    for param_name,p in net.named_parameters():
        lr=2e-7 if param_name.startswith('vision.') else 6e-7 if param_name.startswith('fuse.') else 2e-6
        group.setdefault(lr*MULTIPLIER,[]).append(p)
    opt=torch.optim.AdamW([dict(params=ps,lr=lr) for lr,ps in group.items()],weight_decay=0)
    mp=e.f.mp;lock=mp.Lock()
    logs=[];records=[];pipes=[];workers=[]
    resume=dest/'resume.pth'
    if resume.exists():
        state=torch.load(resume,map_location='cpu',weights_only=True)
        assert state['source']==expected and state['ids']==ids
        net.load_state_dict(state['weights']);opt.load_state_dict(state['opt'])
        records=state['records'];logs=state['logs']
        torch.cuda.set_rng_state(state['rng'])
        tm-=logs[-1]['elapsed']
        del state
    try:
        for i in range(WORKERS):
            a,b=mp.Pipe()
            proc=mp.Process(target=worker,args=(b,root,lock,single))
            proc.start();b.close();pipes.append(a);workers.append(proc)
        for i in range(len(logs),len(ids)//WORKERS):
            actor.trace.clear()
            data,rewards,lengths=gather(pipes,ids[i*WORKERS:(i+1)*WORKERS],actor,pilot,single)
            assert [r['id'] for r in data]==ids[i*WORKERS:(i+1)*WORKERS]
            stats=update(actor,opt,rewards,lengths,group_size=K)
            stats.update(batch=i+1,mixed=sum(0<sum(r['rewards'])<K for r in data),
                won=sum(rewards),decisions=sum(len(s) for r in data for s in r['grip']),elapsed=round(time.time()-tm,2))
            if single:stats['credited']=sum(lengths)
            logs.append(stats);records+=data
            print('PPO',i+1,'of',len(ids)//WORKERS,'wins',stats['won'],'mixed',stats['mixed'],
                  'KL',round(stats.get('kl',0.),6),'sec',stats['elapsed'],flush=True)
            if not pilot and (i+1)%10==0:
                tmp=resume.with_suffix('.tmp')
                torch.save(dict(source=expected,weights=net.state_dict(),opt=opt.state_dict(),ids=ids,
                        records=records,logs=logs,rng=torch.cuda.get_rng_state()),tmp)
                tmp.replace(resume)
            if (i+1)%5==0 or len(records)==len(ids):write(dest/'training.json',dict(history=logs,groups=records))
    finally:
        for p in pipes:
            try:p.send(None)
            except (BrokenPipeError,EOFError,OSError):pass
        for proc in workers:
            proc.join(3)
            if proc.is_alive():proc.terminate();proc.join()
    assert any(x['updated'] for x in logs) and len({r['state_sha'] for r in records})==len(ids)
    with np.load(root/'native123/example.npz') as z:sample=tuple(torch.from_numpy(z[k]) for k in ('rgb','state','step'))
    export(net,sample,dest/'catch.pt')
    assert digest(source)==expected
    info=dict(run=name,algorithm='group PPO',seed=seed,source=expected,plan=digest(plan),
            weights=digest(dest/'catch.pt'),episodes=len(records)*K,branches=K,releases=len(records),pilot=pilot,
            batches=len(logs),mixed=sum(x['mixed'] for x in logs),rewards=sum(x['won'] for x in logs),
            decisions=sum(x['decisions'] for x in logs),training_sha=digest(dest/'training.json'),
            source_rgb=1024,layers=16,width=512,heads=8,sigma=NOISE,temperature=TEMPERATURE,
            lr_multiplier=MULTIPLIER,parameters=sum(p.numel() for p in net.parameters()),
            seconds=time.time()-tm,peak_mib=torch.cuda.max_memory_allocated()//2**20)
    if details:info['selection']=details
    assert info['weights']!=expected
    write(dest/'fit.json',info)
    if resume.is_file():resume.unlink()
    print(info,flush=True)
if __name__=='__main__':run(Path(sys.argv[1]),'--pilot' in sys.argv)
