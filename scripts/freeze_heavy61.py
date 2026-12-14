from pathlib import Path
import json,sys
import numpy as np
root=Path(sys.argv[1])
all_cases=json.loads((root/"frozen.json").read_text())
groups=sorted({r["group"] for r in all_cases})
rng=np.random.default_rng(61101)
indices=rng.permutation(groups)
chosen=[]
queues={g:[all_cases[i] for i in rng.permutation([i for i,r in enumerate(all_cases) if r["group"]==g])] for g in indices}
while len(chosen)<2000:
    for g in indices:
        if queues[g]:chosen.append(queues[g].pop())
        if len(chosen)==2000:break
assert len(chosen)==len({(r["group"],r["id"]) for r in chosen})==2000
assert all(r["grams"]==80 for r in chosen)
out=root/"primary2000.json";out.write_text(json.dumps(chosen,indent=2))
print(len(all_cases),len(groups),len(chosen))
