from benchmark53 import *
from expand53 import search_group
def generate55(root):
    out=root/'policy55';out.mkdir();(out/'solutions').mkdir()
    ids=[53,54,55,57,58,59,61,62]
    save(out/'plan.json',dict(seed=55000,n=64,ids=ids,test_groups=list(TEST_GROUPS)))
    with mp.Pool(7,st.init,(mp.Lock(),)) as pool:
        for row in pool.imap_unordered(run,[(out,i,64,55000,True) for i in [*TEST_GROUPS,*ids]]):print(row,flush=True)
        frozen=[]
        for i in TEST_GROUPS:
            p=out/'test'/str(i)
            if not read(p/'motion.json')['valid']:continue
            for g in (50,80):
                eligible=[r for r in read(p/'cases.json') if r['status']=='eligible' and round(1000*r['spec'].get('ball_mass_kg',.05))==g]
                frozen.extend(dict(group=i,id=r['id'],grams=g) for r in eligible[:5])
        assert frozen
        save(out/'frozen.json',frozen)
        for row in pool.imap_unordered(search_group,[(out,i,120,6) for i in ids if (out/'train'/str(i)/'cases.json').exists()]):print(row,flush=True)
if __name__=='__main__':generate55(Path(sys.argv[1]))
