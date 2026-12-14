"""Freeze training-only paired scenes independently of the earlier expert's success."""
import argparse
from pathlib import Path
import numpy as np
from contact_trigger_expert import mp,st,write
from evaluate_timed_intercept import run_case
from paired_random_releases import read


def hold(job):
    out,source,g=job
    row=run_case((out,source,g,["keep"]),split="train")
    write(out/"holds"/f"{g}.json",row["results"]["keep"])
    return g


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs",type=Path);a=parser.parse_args()
    runs=a.runs;out=runs/"paired_decisions84"
    for sub in ("checks","holds","pairs","demonstrations"):
        (out/sub).mkdir(parents=True,exist_ok=True)
    from shutil import copyfile
    src=runs/"timed_intercept82"/"response.json"
    if not (out/"response.json").exists():copyfile(src,out/"response.json")
    assert (out/"response.json").read_bytes()==src.read_bytes()
    source=runs.parent/"heavy61"
    used={r["group"] for r in read(runs/"visual_intercept81"/"training_manifest.json")}
    used.update(read(runs/"diverse72"/"training.json")["groups"])
    for root in (runs/"paired200_80",runs/"timed_intercept82",runs/"verified_bc78",runs/"infer906_79"):
        used.update(r["group"] for r in read(root/"fresh"/"primary2000.json"))
    m=out/"scenes.json"
    if not m.is_file():
        eligible=sorted(int(f.parent.name) for f in (source/"train").glob("8*/0.npz") if
                        (f.parent/"natural_outcome.json").is_file() and int(f.parent.name) not in used)
        groups=np.random.default_rng(840917).choice(eligible,512,replace=False).tolist()
        write(m,dict(seed=840917,source=str(source),groups=groups,decision_ms=20,ball_grams=80))
    groups=read(m)["groups"]
    assert len(groups)==len(set(groups))==512 and used.isdisjoint(groups)
    with mp.Pool(9,st.init,(mp.Lock(),)) as pool:
        list(pool.imap_unordered(hold,[(out,source,g) for g in groups if not (out/"holds"/f"{g}.json").exists()]))
    print("hold evaluated",len(groups),flush=True)
