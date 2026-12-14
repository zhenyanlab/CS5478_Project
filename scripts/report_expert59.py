"""Export time-aligned positions for every pair and a figure for a verified catch."""
import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def angle(a, b):
    length = np.linalg.norm(a) * np.linalg.norm(b)
    if length < 1e-10:
        return None
    return float(np.degrees(np.arccos(np.clip(np.dot(a, b) / length, -1, 1))))


def summarize(root, output):
    groups = []
    ticks = []
    for dataset in ("fresh56", "fresh58"):
        paired = output / dataset / "paired"
        records = [r for p in sorted(paired.glob("group_*.json")) for r in json.loads(p.read_text())]
        frozen = json.loads((root / dataset / "frozen.json").read_text())
        expected = {(c["group"], c["id"]) for c in frozen if c["grams"] == 80}
        assert len(records) == len(expected) == 36
        assert {(r["group"], r["id"]) for r in records} == expected
        for r in records:
            key = (r["group"], r["id"])
            with np.load(paired / ("%d_%d.npz" % key)) as z:
                a, b = z["model_xyz"], z["expert_xyz"]
                m, e = z["model_cmd"], z["expert_cmd"]
            np.testing.assert_array_equal(a[0], b[0])
            for j in range(min(len(a),len(b))):
                row = dict(dataset=dataset, group=key[0], id=key[1], caught=r["caught"], ms=20*j,
                           separation_mm=1000*float(np.linalg.norm(a[j,:3]-b[j,:3])),
                           model_object_gap_mm=1000*float(np.linalg.norm(a[j,:3]-a[j,3:])),
                           expert_object_gap_mm=1000*float(np.linalg.norm(b[j,:3]-b[j,3:])))
                for name, xyz in (("model",a),("expert",b)):
                    for col, value in zip(("hand_x","hand_y","hand_z","cylinder_x","cylinder_y","cylinder_z"),xyz[j]):
                        row[name+"_"+col+"_m"] = float(value)
                ticks.append(row)
            r.update(first_cmd_angle_deg=angle(m[0,:3],e[0,:3]),
                     model_first_speed=float(np.linalg.norm(m[0,:3])), expert_first_speed=float(np.linalg.norm(e[0,:3])),
                     model_first_v=m[0,:3].tolist(), expert_first_v=e[0,:3].tolist(),
                     first_grip_equal=bool(m[0,3]==e[0,3]))
        groups.extend(records)
    with (output/"trajectories.csv").open("w",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(ticks[0]));writer.writeheader();writer.writerows(ticks)
    successes = sorted((r for r in groups if r["caught"]),key=lambda r:(r["dataset"],r["group"],r["id"]))
    summary = dict(n=len(groups), budget=240, successful=successes,
                   by_set={dataset:sum(r["caught"] and r["dataset"]==dataset for r in groups) for dataset in ("fresh56","fresh58")},
                   model_touch=sum(r["model_touched"] for r in groups), expert_touch=sum(r["expert_touched"] for r in groups),
                   swaps={k:sum(r["swaps"][k] for r in successes) for k in (successes[0]["swaps"] if successes else [])})
    (output/"summary.json").write_text(json.dumps(summary,indent=2))
    if successes:
        r=successes[0]
        sel=[t for t in ticks if all(t[k]==r[k] for k in ("dataset","group","id"))]
        t=np.array([x['ms'] for x in sel])
        fig,axes=plt.subplots(1,3,figsize=(10,3.7),layout='constrained')
        for ax,axis in zip(axes,"xyz"):
            origin=sel[0]['model_hand_'+axis+'_m']
            for source,color in [('model','#b8412a'),('expert','#126b9a')]:
                for part,style in [('hand','-'),('cylinder','--')]:
                    vals=[1000*(row[f'{source}_{part}_{axis}_m']-origin) for row in sel]
                    ax.plot(t,vals,style,marker='o' if part=='hand' else None,color=color,label=f'{source} {part}')
            ax.set_title('World '+axis.upper());ax.set_xlabel('ms after recovery trigger');ax.grid(alpha=.2)
        axes[0].set_ylabel('mm from initial grasp point');axes[-1].legend(fontsize=7)
        fig.suptitle(f"80 g impact | {r['dataset']}, group {r['group']}, case {r['id']} | expert held 12 s")
        fig.savefig(output/'trajectory.png',dpi=170);plt.close(fig)
    print(json.dumps(summary))

if __name__=='__main__':
    summarize(*map(Path,sys.argv[1:3]))
