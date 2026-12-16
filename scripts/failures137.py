"""Paired action substitutions in archived V137 trials, for diagnostics only."""
from preclose137 import (ROOT,st,mp,read,digest,hashlib,np,json,csv,time,transport,
    e,geometry,fork,recovery_opening,closings)
OUT=ROOT.parents[1].parent/'output/mt137/failures'
MASKS={'original':0,'move':1,'turn':2,'jaw':4,'move_turn':3,'move_jaw':5,'turn_jaw':6,'expert':7,
       'first20':7,'first40':7}
BITS=np.array([1,1,1,2,2,2,4])

def mix(model,expert,mode):
    n=min(len(model),len(expert),{'first20':1,'first40':2}.get(mode,len(model)))
    u=model.copy()
    cols=(BITS&MASKS[mode])>0
    u[:n,cols]=expert[:n,cols]
    return u

def full_expert(start,z):
    a=z['expert_actions'];p=z['expert_post']
    b,held,gap=e.replay(start,a,p)
    assert gap>=1
    anchor=b.data.xpos[b.ids.hand_body].copy()
    u=[]
    for _ in range(50):
        v=e.carry(b,anchor);u.append(v)
        st.step_legal(b,v,after_substep=lambda s:held.append(e.fast_contact(s)))
    np.testing.assert_array_equal(held[:501],z['expert_hold'])
    return np.vstack([a,u])

def rollout(start,seq,z,r,name):
    # Mix on the release clock. Each sequence includes the 10 recorded model
    # decisions after initial contact when available. Never invent network actions.
    cmd,post=e.rollout(start,lambda b,j:seq[j],len(seq))
    status=e.score(start,cmd,post,z['contacts'],r['release'])
    if name in ('original','expert'):
        label='model' if name=='original' else 'expert'
        np.testing.assert_array_equal(cmd,z[label+'_actions'])
        np.testing.assert_array_equal(post,z[label+'_post'])
    if not status['caught']:
        return dict(kind='miss',ms=2*len(post),timeout=status['timeout'])
    b,held,gap=e.replay(start,cmd,post)
    active=bool(status['active'] and gap>=1)
    if not active and name!='original':
        return dict(kind='invalid',ms=len(post)*2)
    def watch(s):held.append(e.fast_contact(s))
    if name=='expert':seq=cmd
    with recovery_opening(10):
        for v in seq[len(cmd):]:st.step_legal(b,v,after_substep=watch)
    anchor=b.data.xpos[b.ids.hand_body].copy()
    while len(held)<501:
        st.step_legal(b,e.carry(b,anchor),after_substep=watch)
    c=np.asarray(held[:501])
    ok=(c[:,3]>0)&(c[:,1]==0)
    if name in ('original','expert'):
        np.testing.assert_array_equal(c,z[label+'_hold'])
    kind='invalid' if not active else 'stable' if ok.all() else 'ground' if c[:,1].any() else 'interrupted'
    return dict(kind=kind,ms=2*len(post),free=status['free_ms'],gap=float(gap),
        loss=None if ok.all() else int(2*np.flatnonzero(~ok)[0]))

def case(job):
    src,r=job;i=r['index'];t=r['release']
    snaps,arr,meta=transport(r['seed'],range(t-30,t))
    s=snaps[t][0]
    assert r['eligible'] and meta['release']==t and meta['hit']['tick']==r['hit']['tick'] and r['strike']['ball_mass_kg']==.08
    assert hashlib.sha256(np.r_[s.data.qpos,s.data.qvel].tobytes()).hexdigest()==r['state_sha']
    with np.load(src/f'{i}.npz') as data:z=dict(data)
    for name in ('contacts','pre','approach'):np.testing.assert_array_equal(z[name],arr[name])
    n=len(z['model_actions']);ex=full_expert(s,z)
    model=z['model_actions']
    if 'model_extra' in z:model=np.vstack([model,z['model_extra']])
    assert len(model)>=len(z['expert_actions'])
    result={};cache={}
    for name in MASKS:
        seq=mix(model,ex,name)
        # When all seven channels use the expert, hand off to the original
        # carry controller at expert contact and check every reference sample.
        if name=='expert':seq=z['expert_actions']
        key=seq.tobytes()
        if name in ('original','expert') or key not in cache:
            cache[key]=rollout(s,seq,z,r,name)
        result[name]=cache[key]
    assert result['expert']['kind']=='stable'
    expected=r['model']
    label='miss' if not expected['caught'] else 'invalid' if not expected['active'] else 'stable' if expected['stable'] else 'ground' if expected['ground'] else 'interrupted'
    assert label==result['original']['kind']
    matched={}
    if label=='miss':
        # Compare both trajectories at the expert's first bilateral contact.
        k=len(z['expert_post']);counter=0;b=fork(s)
        def observe(state):
            nonlocal counter
            counter+=1
            if counter==k:matched.update(geometry(state))
        with recovery_opening(10):
            for u in model[:(k+9)//10]:st.step_legal(b,u,after_substep=observe)
        assert matched and not z['model_post'][-1,3] and z['model_post'][-1,1]
    return dict(index=i,original_len=n,expert_len=len(z['expert_actions']),matched=matched,branches=result)

def main():
    data=read(ROOT/'results.json')
    assert data['model']==digest(ROOT/'catch.pt') and read(ROOT/'checked.json')['source']==digest(ROOT/'results.json')
    jobs=[(ROOT/'eval'/data['run'],r) for r in data['rows'] if r['eligible']]
    assert len(jobs)==103
    OUT.mkdir(exist_ok=True,parents=True)
    cases=[];start=time.time()
    with mp.Pool(8,st.init,(mp.Lock(),)) as pool:
        for i,r in enumerate(pool.imap(case,jobs),1):
            cases.append(r)
            if i%10==0:print(i,round(time.time()-start,1),flush=True)
    (OUT/'replay.json').write_text(json.dumps(dict(source=digest(ROOT/'results.json'),cases=cases),indent=2,allow_nan=False),encoding='utf8')
    for name in MASKS:
        print(name,sum(x['branches'][name]['kind']=='stable' for x in cases))
if __name__=='__main__':main()
