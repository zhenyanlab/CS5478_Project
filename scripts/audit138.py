"""Reproduce the V138 contact audit exclusively from archived commands."""
from pathlib import Path
import json,hashlib
from retry_audit137 import case,mp,st,read,digest
from diagnose112 import np,transport,mujoco,fast_contact,fork,recovery_opening

ROOT=Path('results/heavy61_delivery/joint138')
OUT=Path('output/mt138')

def free_intervals(rows,gaps):
    free=(rows[:,0]==0)&(rows[:,1]==0)
    edges=np.diff(np.r_[False,free,False].astype(int))
    return [(2*int(a),2*int(b-a),float(max(gaps[a:b]))) for a,b in
            zip(np.flatnonzero(edges==1),np.flatnonzero(edges==-1),strict=True)]

def separation(job):
    folder,r,*options=job
    idx=r['index'];t=r['release']
    snaps,arr,meta=transport(r['seed'])
    start=snaps[t][0]
    assert meta['release']==t
    assert hashlib.sha256(np.r_[start.data.qpos,start.data.qvel].tobytes()).hexdigest()==r['state_sha']
    result=dict(index=idx)
    with np.load(folder/f'{idx}.npz') as z:
        np.testing.assert_array_equal(z['contacts'],arr['contacts'])
        for who,active in [('expert',r['eligible']),('model',r['model']['active'])]:
            if not active:continue
            b=fork(start);m=b.model;ids=b.ids
            pads=np.flatnonzero(np.isin(m.geom_bodyid,[ids.left_body,ids.right_body]) &
                (m.geom_contype!=0) & (m.geom_type==mujoco.mjtGeom.mjGEOM_BOX))
            tmp=mujoco.MjData(m);rows=[];gaps=[]
            actions=z[who+'_actions']
            n=len(z[who+'_post'])
            observe_at=set()
            if options and r['eligible'] and r['model']['active']:
                closing=np.flatnonzero((actions[1:,6]>0)&(actions[:-1,6]<0))
                assert len(closing)>0
                observe_at={int(closing[-1]*10),int((closing[-1]+1)*10),n}
                assert len(observe_at)==3
                result[who+'_geometry']=[]
            def observe(sim):
                row=fast_contact(sim);gap=0.
                if len(rows) in observe_at or (not row[0] and not row[1]):
                    tmp.qpos[:]=sim.data.qpos
                    mujoco.mj_kinematics(m,tmp)
                if len(rows) in observe_at:
                    hand=tmp.xmat[ids.hand_body].reshape(3,3)
                    axis=tmp.xmat[ids.object_body].reshape(3,3)[:,2]
                    delta=tmp.xpos[ids.object_body]-tmp.xpos[ids.hand_body]-.103*hand[:,2]
                    result[who+'_geometry'].append(dict(ms=2*len(rows),jaw=hand[:,1].tolist(),
                        axis=axis.tolist(),radial=float(1000*np.linalg.norm(delta-axis*(axis@delta)))))
                if not row[0] and not row[1]:
                    gap=max(0.,1000*min(mujoco.mj_geomDistance(m,tmp,int(k),ids.object_geom,1.,None) for k in pads))
                gaps.append(gap);rows.append(row)
            observe(b)
            with recovery_opening(10):
                for u in actions:st.step_legal(b,u,after_substep=observe)
            np.testing.assert_array_equal(rows[1:n+1],z[who+'_post'])
            runs=free_intervals(np.array(rows[:n+1]),gaps)
            result[who]=dict(intervals=runs,clear=any(ms>=20 and g>=1 for _,ms,g in runs))
    return result

def audit(root=ROOT,baseline=False,out=OUT,geometry=False):
    data=read(root/'results.json')
    score=read(root/'checked.json')
    assert digest(root/'results.json')==score['source'] and digest(root/'catch.pt')==data['model']
    jobs=[(root/'eval'/data['run'],r) for r in data['rows']
          if r['eligible'] and r['model']['caught'] and not r['model']['active']]
    assert len(jobs)==score['counts'].get('invalid',0)
    with mp.Pool(7,st.init,(mp.Lock(),)) as pool:
        rows=[] if baseline else pool.map(case,jobs)
        checks=pool.map(separation,[(root/'eval'/data['run'],r,*([True] if geometry else [])) for r in data['rows']
                                     if r['eligible'] or r['model']['active']])
    dest=out/(('separation'+root.name[-3:]+'.json') if baseline else 'separation.json')
    dest.write_text(json.dumps(checks,allow_nan=False,indent=2),encoding='utf8')
    for who in ('expert','model'):
        print(who,'separation exceptions',[r['index'] for r in checks if who in r and not r[who]['clear']])
    if baseline:return
    assert [r['index'] for r in rows]==[r['index'] for _,r in jobs]
    (out/'retry.json').write_text(json.dumps(rows,allow_nan=False,indent=2),encoding='utf8')
    print('invalid',len(rows),'later qualified',sum(r['found'] is not None for r in rows),
          'later held',[r['index'] for r in rows if r['found'] and r['found']['stable']])

if __name__=='__main__':
    import sys
    if '--baseline' in sys.argv:audit(ROOT.parent/'scratch137',True)
    elif '--track' in sys.argv:audit(ROOT.parent/'track139',out=OUT.parent/'mt139',geometry=True)
    elif '--repair' in sys.argv:audit(ROOT.parent/'repair140',out=OUT.parent/'mt140',geometry=True)
    elif '--simple' in sys.argv:audit(ROOT.parent/'simple141',out=OUT.parent/'mt141',geometry=True)
    elif '--scratch142' in sys.argv:audit(ROOT.parent/'scratch142',out=OUT.parent/'mt142',geometry=True)
    elif '--prev-track' in sys.argv:audit(ROOT,True,OUT.parent/'mt139',geometry=True)
    else:audit()
