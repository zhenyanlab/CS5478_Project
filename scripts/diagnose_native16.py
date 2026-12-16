"""Offline intervention audit of native16 records. Never score again or modify a source trace."""
from diagnose112 import (st,mp,read,digest,write,transport,fork,fast_contact,
                         recovery_opening,mujoco,np,hashlib,Path,carry,score)
from fresh108 import rollout
from eval111 import replay
from grasp_outcome import record_outcome
from envs.simulation.grasp_quality import body_twist
from collect_random_positions import FN_PAD_MIN
from collections import Counter
import time

BASE=Path('results/heavy61_delivery/native16')
OUTPUT=Path('output/native16-contact')
MASKS=('none','T','R','G','TR','TG','RG','TRG')

def combine(m,e,key):
    assert m.shape==e.shape and m.shape[1]==7
    u=m.copy()
    for name,idx in [('T',slice(0,3)),('R',slice(3,6)),('G',slice(6,7))]:
        if name in key:u[:,idx]=e[:,idx]
    return u

def forces(s):
    ids=s.ids;fn=np.zeros(6);loads=[[],[]]
    for i,c in enumerate(s.data.contact):
        pair=s.model.geom_bodyid[[c.geom1,c.geom2]]
        if ids.object_body not in pair:continue
        for j,b in enumerate([ids.left_body,ids.right_body]):
            if b in pair:
                mujoco.mj_contactForce(s.model,s.data,i,fn)
                loads[j].append(abs(float(fn[0])))
    return [max(x,default=0.) for x in loads], [sum(x) for x in loads]

def twist(s):
    b=fork(s);m,d,h,o=b.model,b.data,b.ids.hand_body,b.ids.object_body
    mujoco.mj_forward(m,d)
    _,spin=body_twist(m,d,o);_,wh=body_twist(m,d,h)
    axis=d.xmat[o].reshape(3,3)[:,2]
    return float(np.linalg.norm(np.cross(spin-wh,axis)))

def outcome(c):
    assert len(c)==501
    c=np.asarray(c)
    return bool(c[:,3].all() and not c[:,1].any())

def baseline(s,z,ref):
    # Check original model actions, including the uninterruptible tail of the contact tick.
    b=fork(s);n=len(z['model_post']);rows=[];loads=[];angular=[]
    def step(q):
        rows.append(fast_contact(q))
        if len(rows) in [n-10,n]:angular.append(twist(q))
        if n<=len(rows)<=n+500:loads.append(forces(q))
    with recovery_opening(10):
        for u in z['model_actions']:st.step_legal(b,u,after_substep=step)
    np.testing.assert_array_equal(rows[:n],z['model_post'])
    at_tick=fork(b);tail=rows[n-1:]
    with recovery_opening(10):
        for u in z['model_extra']:st.step_legal(b,u,after_substep=step)
    for u in z['model_fixed']:st.step_legal(b,u,after_substep=step)
    hold=np.array(rows[n-1:n+500])
    np.testing.assert_array_equal(hold,z['model_hold'])
    assert outcome(hold)==ref['stable'] and len(loads)==501
    loads=np.array(loads)
    np.testing.assert_array_equal((loads[:,0,:]>=FN_PAD_MIN).all(1),hold[:,3])
    extra=z['model_extra']
    info=dict(forces=loads[0,1].tolist(),spin=angular[-1],pre_spin=angular[0] if len(angular)==2 else None,
              before_control=not outcome_short(tail),open_after=bool((extra[:,6]<0).any()))
    if not ref['stable']:
        loss=ref['first_loss_ms']//2
        assert not hold[loss,3] or hold[loss,1]
        info.update(first_loss=loss*2,ground=bool(hold[loss,1]),sides=int((loads[loss,0,:]>=FN_PAD_MIN).sum()),
                    touched=bool(hold[loss,0]),regain=bool(hold[loss+1:,3].any()),
                    opened_before=bool(any(u[6]<0 and ref['wait']+20*j<loss*2 for j,u in enumerate(extra))))
    for name in ['G','R','T']:
        # Change one post-contact command group only during the 10 settling commands.
        x=fork(at_tick);c=tail.copy()
        anchor=x.data.xpos[x.ids.hand_body].copy()
        def add(q):c.append(fast_contact(q))
        with recovery_opening(10):
            for u in extra:
                a=combine(u[None],carry(x,anchor)[None],name)[0]
                st.step_legal(x,a,after_substep=add)
        anchor=x.data.xpos[x.ids.hand_body].copy()
        for _ in range(40):st.step_legal(x,carry(x,anchor),after_substep=add)
        info['post_'+name]=outcome(c[:501])
    return info

def outcome_short(c):
    return all(not x[1] and x[3] for x in c)

def intervene(s,z,r):
    m=z['model_actions'];e=z['expert_actions']
    # Only use archived decisions at a common wall-clock tick from release.
    # Extend the shorter pursuit by its own recorded settling commands.
    expert=record_outcome(fork(s),e,z['expert_post'],fast_contact)
    np.testing.assert_array_equal(expert['outcome_contacts'],z['expert_hold'])
    n=max(len(m),len(e))
    ex=np.vstack([e,expert['outcome_actions']])[:n]
    mo=np.vstack([m,z['model_extra']])[:n] if 'model_extra' in z else m
    assert len(mo)==len(ex)==n
    results={}
    for name in MASKS:
        commands=combine(mo,ex,name)
        u,c=rollout(s,lambda b,j:commands[j],n)
        if name in ('none','TRG'):
            who='model' if name=='none' else 'expert'
            np.testing.assert_array_equal(u,z[who+'_actions'])
            np.testing.assert_array_equal(c,z[who+'_post'])
        if not c[-1,3] or c[-1,1]:
            results[name]='miss' if c[-1,1] else 'end'
            continue
        stat=score(s,u,c,z['contacts'],r['release'])
        if not stat['active'] or replay(s,u,c)[2]<1.:
            results[name]='invalid';continue
        if name=='TRG':hold=expert['outcome_contacts']
        else:hold=record_outcome(fork(s),u,c,fast_contact)['outcome_contacts']
        results[name]='stable' if outcome(hold) else 'lost'
    assert results['TRG']=='stable'
    assert (results['none'] in ('lost','stable'))==r['model']['active']
    return results

def process(job):
    src,r,cat=job;i=r['index'];t=r['release']
    snaps,arr,meta=transport(r['seed'])
    assert meta['release']==t and meta['hit']['tick']==r['hit']['tick']
    s=snaps[t][0]
    assert hashlib.sha256(np.r_[s.data.qpos,s.data.qvel].tobytes()).hexdigest()==r['state_sha']
    with np.load(src/f'{i}.npz') as z:
        for k in ('pre','approach','contacts'):np.testing.assert_array_equal(arr[k],z[k])
        check=baseline(s,z,r['model']) if r['model']['active'] else {}
        trial=intervene(s,z,r)
    return dict(index=i,category=cat,check=check,trial=trial)

def main():
    start=time.time()
    data=read(BASE/'results.json');audit=read(BASE/'audit/replay.json')
    assert data['model']==digest(BASE/'catch.pt') and audit['source']==digest(BASE/'results.json')
    rows=[(BASE/'eval'/data['run'],r,a['category']) for r,a in zip(
        [v for v in data['rows'] if v['eligible']],audit['rows']) if r['index']==a['index']]
    assert len(rows)==121
    OUTPUT.mkdir(exist_ok=True)
    records=[]
    with mp.Pool(8,st.init,(mp.Lock(),)) as p:
        for row in p.imap(process,rows):
            records.append(row)
            if len(records)%15==0:print(len(records),round(time.time()-start,2),flush=True)
    assert audit['source']==digest(BASE/'results.json')
    write(OUTPUT/'audit.json',dict(source=audit['source'],model=data['model'],rows=records))
    for cat in ('stable','lost','invalid','miss'):
        subset=[r for r in records if r['category']==cat]
        print(cat,len(subset),{k:sum(x['trial'][k]=='stable' for x in subset) for k in MASKS})
        if cat in ('stable','lost'):
            print(Counter(k for r in subset for k,v in r['check'].items() if v is True))

if __name__=='__main__':main()
