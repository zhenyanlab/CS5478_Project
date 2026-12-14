"""Generate a new all-80g train/test split. Distinct trajectories for each split."""
from pathlib import Path
import sys
from benchmark53 import read, save
from wide_impacts import run, TEST_GROUPS
from expand53 import search_group
from moving_dataset import st, mp

def build(root):
    root.mkdir(parents=True)
    (root/"solutions").mkdir()
    train=[g for g in range(65,89) if g%4]
    save(root/"plan.json",dict(seed=61000, n=96, ids=train,test_groups=list(TEST_GROUPS),ball_mass_kg=.08))
    with mp.Pool(8,st.init,(mp.Lock(),)) as pool:
        for split,groups in (("test",TEST_GROUPS),("train",train)):
            for row in pool.imap_unordered(run,[(root,g,96,61000,True,"heavy") for g in groups]):print(split,row,flush=True)
            frozen=[]
            for g in groups:
                path=root/split/str(g)
                if not read(path/"motion.json")["valid"]:continue
                cases=read(path/"cases.json")
                assert len(cases)==96 and all(c["spec"].get("ball_mass_kg")==.08 for c in cases)
                frozen.extend(dict(group=g,id=c["id"],grams=80) for c in cases if c["status"]=="eligible")
            save(root/(split+"_eligible.json"),frozen)
        jobs=[(root,g,160,8) for g in train if (root/"train"/str(g)/"cases.json").exists()]
        for row in pool.imap_unordered(search_group,jobs):print("search",row,flush=True)

if __name__=="__main__":build(Path(sys.argv[1]))
