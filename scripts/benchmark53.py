"""Independent paired benchmark. Fix the first eligible events before fitting."""
import torch
from wide_impacts import run,TEST_GROUPS
from moving_dataset import *
from direct52 import load_direct,rollout,read,save

def generate(out,seed=54000):
    out.mkdir()
    cfg=dict(seed=seed,n=64,ids=TEST_GROUPS,test_groups=TEST_GROUPS)
    save(out/'plan.json',cfg)
    with mp.Pool(5,st.init,(mp.Lock(),)) as pool:
        for result in pool.imap_unordered(run,[(out,i,64,seed,True) for i in TEST_GROUPS]):print(result,flush=True)
    frozen=[]
    for i in TEST_GROUPS:
        p=out/'test'/str(i)
        assert read(p/'motion.json')['valid']
        rows=read(p/'cases.json')
        for heavy in (False,True):
            for r in [r for r in rows if r['status']=='eligible' and ('ball_mass_kg' in r['spec'])==heavy][:6]:
                frozen.append(dict(group=i,id=r['id'],grams=80 if heavy else 50))
    save(out/'frozen.json',frozen)

def evaluate(root,name):
    from feedback52 import jobs
    torch.set_num_threads(1);st.base=st.make_cylinder_sim()[0]
    test=root/'independent54';out=root/'expanded53'
    pred=load_direct(root/'direct52/direct.pt' if name=='old' else out/'direct.pt')
    work=[]
    for case in read(test/'frozen.json'):
        p=test/'test'/str(case['group']);r=read(p/'cases.json')[case['id']]
        work.append(('independent',p,r))
    if name=='new':work.extend(('previous',p,r) for p,r in jobs(root/'fresh52'))
    results=[];records=out/('actions_'+name);records.mkdir(exist_ok=True)
    for split,p,r in work:
        key=f"{split}_{p.name}_{r['id']}"
        metrics,_=rollout(st.base,p,r,pred,opening=10,record_path=records/(key+'.npz'))
        results.append(dict(split=split,group=int(p.name),id=r['id'],grams=round(1000*r['spec'].get('ball_mass_kg',.05)),**metrics))
        save(out/(name+'_eval.partial.json'),results)
        print(key,metrics['caught'],flush=True)
    save(out/(name+'_eval.json'),results)
if __name__=='__main__':
    if sys.argv[2]=='fresh56':generate(Path(sys.argv[1])/'fresh56',56000)
    elif sys.argv[2]=='generate':generate(Path(sys.argv[1])/'independent54')
    else:evaluate(Path(sys.argv[1]),sys.argv[2])
