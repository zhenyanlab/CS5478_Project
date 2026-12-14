"""Measure actual cylinder motion among successful impacts at a shared launch pose."""
import argparse
from collections import Counter, defaultdict
from itertools import combinations
import json
from pathlib import Path

import numpy as np


def measure(root):
    groups = defaultdict(list)
    coverage = Counter()
    for file in sorted((root/"labels").glob("heavy*.npz")):
        if ".partial." in file.name:
            continue
        _, arm, case, trial = file.stem.split("_")
        coverage[arm] += 1
        with np.load(root/"data"/file.name) as data, np.load(file) as label:
            shift = int(data["carry_ticks"])
            # Index seven is the first decision after confirmed loss of contact.
            physical = label["physical"][7]
            groups[(arm,shift)].append((file.stem, physical[:3], data["proprio"][0,-1,34:41],
                                physical[9:12]-physical[3:6]))
    examples = {}
    considered = qualifying = new_variation_pairs = 0
    for (arm,shift),rows in groups.items():
        selected = examples.get(arm)
        for a,b in combinations(rows,2):
            distance = float(np.linalg.norm(a[1]-b[1]))
            if distance>.01 or np.max(np.abs(a[2]-b[2]))>.04:
                continue
            s1,s2=np.linalg.norm(a[3]),np.linalg.norm(b[3])
            if min(s1,s2)<.1:
                continue
            considered += 1
            angle=float(np.degrees(np.arccos(np.clip(np.dot(a[3],b[3])/(s1*s2),-1,1))))
            if angle>=30 and abs(s1-s2)>=.2:
                qualifying += 1
                varied = any(int(n.split("_")[-1])>=100000 for n in (a[0],b[0]))
                new_variation_pairs += int(varied)
                if selected is None or (varied,angle)>(selected["new_proposal"],selected["angle_deg"]):
                    selected=dict(arm=arm,launch_tick=shift,examples=[a[0],b[0]],grip_gap_mm=distance*1000,
                                  new_proposal=varied,angle_deg=angle,speeds_mps=[float(s1),float(s2)])
        if selected:
            examples[arm]=selected
    return dict(labeled_sequences=sum(coverage.values()),coverage=dict(coverage),considered_pairs=considered,
                qualifying_pairs=qualifying,new_variation_pairs=new_variation_pairs,examples=list(examples.values()))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("dataset",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    report=measure(args.dataset)
    args.output.write_text(json.dumps(report,indent=2))
    print(report["labeled_sequences"],len(report["coverage"]),report["qualifying_pairs"],len(report["examples"]))
