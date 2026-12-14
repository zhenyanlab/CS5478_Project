"""Large independent 80 g evaluation collection with trajectory-level separation."""
from pathlib import Path
import sys
from benchmark53 import read, save
from wide_impacts import run
from moving_dataset import st, mp

if __name__ == "__main__":
    root=Path(sys.argv[1]);root.mkdir(parents=True,exist_ok=True)
    seed=81000
    ids=list(range(201,265))
    save(root/"plan.json",dict(seed=seed,n=112,ids=ids,test_groups=ids,ball_mass_kg=.08))
    todo=[g for g in ids if not (root/"test"/str(g)/"cases.json").exists() and not (root/"test"/str(g)/"motion.json").exists()]
    with mp.Pool(8,st.init,(mp.Lock(),)) as pool:
        for row in pool.imap_unordered(run,[(root,g,112,seed,True,"heavy","test") for g in todo]):
            print(row,flush=True)
    records=[]
    for g in ids:
        p=root/"test"/str(g)
        if not read(p/"motion.json")["valid"]:continue
        table=read(p/"cases.json")
        assert len(table)==112 and all(r["spec"].get("ball_mass_kg")==.08 for r in table)
        for r in table:
            if r["status"]=="eligible":
                assert (p/(str(r["id"])+".npz")).is_file()
                records.append(dict(group=g,id=r["id"],grams=80))
    assert len(records)>=3000
    save(root/"frozen.json",records)
    print(len(records),"frozen",flush=True)
