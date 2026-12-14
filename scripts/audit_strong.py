"""Separate random paired statistics from selected recovery trials."""
from train_selector import evaluate,load_bank,torch,st,Path,np,json,sys

def audit(root):
    cfg=json.loads((root/'plan.json').read_text());pairs=[];jobs=[]
    for i in cfg['ids']:
        p=root/'train'/str(i);rows=json.loads((p/'cases.json').read_text())
        sample=[r for r in rows if r['random']];assert len(sample)==24
        pairs.extend(sample)
        candidates=[]
        for r in rows:
            if r['status']=='unused':continue
            a,b=r['before'],r['after']
            assert b['mass']==(cfg.get('ball_mass_kg') or a['mass']) and np.isclose(b['speed'],cfg['velocity_scale']*a['speed'])
            if not b['detached']:continue
            with np.load(p/f"{r['id']}.npz") as f:
                assert np.allclose(f['pre'][:,6],1) and not f['contacts'][-10:,:2].any()
                assert np.isclose(np.linalg.norm(f['forces'].sum(0))*.002,b['impulse'])
            if a['hit'] and b['impulse']>a['impulse']*1.15:candidates.append(r)
        jobs.extend((p,r) for r in sorted(candidates,key=lambda r:r['rank'])[:2])
    result=dict(n=len(pairs),increase=sum(r['after']['impulse']>r['before']['impulse'] for r in pairs))
    for key in ['before','after']:
        result[key]=dict(detached=sum(r[key]['detached'] for r in pairs),hit=sum(r[key]['hit'] for r in pairs),
                         **{k:float(np.median([r[key][k] for r in pairs])) for k in ['speed','peak','impulse','mass']})
    result['selected']=[p.name+'_'+str(r['id']) for p,r in jobs]
    (root/'paired.json').write_text(json.dumps(result,indent=2));print(result,flush=True)
    return jobs

if __name__=='__main__':
    root=Path(sys.argv[1]);jobs=audit(root)
    if 'eval' in sys.argv:
        torch.set_num_threads(1);st.base=st.make_cylinder_sim()[0]
        model,bank=load_bank(root.parent/'selector49/selector.pt')
        rows=[]
        for p,r in jobs:
            result=evaluate(p,r,model,bank)
            rows.append(dict(**result,before=r['before'],after=r['after']))
            print(result,flush=True);(root/'partial.json').write_text(json.dumps(rows))
        (root/'evaluation.json').write_text(json.dumps(rows,indent=2))
