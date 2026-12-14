"""Replay the frozen visual controller on training transports to locate its first failed close."""
import argparse
from pathlib import Path
from functools import partial
from evaluate_timed_intercept import run_case
from contact_trigger_expert import mp,st,write
from paired_random_releases import read

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("runs",type=Path);a=p.parse_args()
    out=a.runs/"retry_expert83"
    out.mkdir(exist_ok=True)
    trained=read(a.runs/"visual_intercept81"/"training_manifest.json")
    jobs=[(a.runs/"timed_intercept82",Path(r["root"]),r["group"],["both"]) for r in trained]
    with mp.Pool(7,st.init,(mp.Lock(),)) as pool:
        rows=pool.map(partial(run_case,split="train"),jobs)
    write(out/"train_baseline.json",rows)
    print(len(rows),flush=True)
