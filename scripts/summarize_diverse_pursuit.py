"""Summarize contact outcomes and per-tick physical errors on matched observations."""
import argparse
import json
from pathlib import Path

import numpy as np

from controllers.recovery.action_map import AIRBORNE_V3, hand_translation
from natural_impacts import write


def median(values):
    return float(np.median(values)) if values else None


def summarize(out, split):
    path=out/(split+".json")
    rows=json.loads(path.read_text())
    result={}
    for mode in ("immediate","delayed"):
        pairs=[r["results"][mode] for r in rows]
        conds=list(pairs[0])
        metrics={}
        for key in conds:
            rec=[p[key] for p in pairs]
            cs=sum(v["caught"] for v in rec)
            by_ms={}
            for ms in range(0,121,20):
                samples=[s for v in rec for s in v.get("measurements",[]) if s["ms"]==ms]
                if not samples:
                    continue
                by_ms[str(ms)]=dict(n=len(samples),position_mm=median([s["error"][0] for s in samples]),
                                    velocity_mps=median([s["error"][1] for s in samples]),
                                    relative_position_mm=median([s["relative_position_mm"] for s in samples]),
                                    relative_speed_mps=median([s["relative_speed_mps"] for s in samples]))
                if "calibrated_same_frame" in samples[0]:
                    by_ms[str(ms)].update(same_frame_position_mm=median([s["calibrated_same_frame"][0] for s in samples]),
                                          same_frame_velocity_mps=median([s["calibrated_same_frame"][1] for s in samples]))
            metrics[key]=dict(caught=cs,total=len(rec),by_ms=by_ms,
                              gained=sum(p[key]["caught"] and not p["previous"]["caught"] for p in pairs),
                              lost=sum(p["previous"]["caught"] and not p[key]["caught"] for p in pairs))
        if split=="diagnosis":
            sensitivity=[]
            for r in rows:
                if not r["results"][mode]["previous"]["triggered"]:continue
                local=[]
                for v in ("previous","exact"):
                    with np.load(out/"traces"/f"{split}_{r['group']}_{mode}_{v}.npz") as z:
                        local.append(hand_translation(z["actions"][0], AIRBORNE_V3))
                sensitivity.append(float(np.linalg.norm(local[0]-local[1])))
            metrics["first_velocity_change_mps"]=median(sensitivity)
            metrics["archive_outcome_changes"]=sum(v["caught"]!=v["archived_caught"] for v in (p["previous"] for p in pairs) if v["triggered"])
        result[mode]=metrics
    write(out/(split+"_summary.json"),result)
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("out",type=Path)
    p.add_argument("split",choices=("diagnosis","test"))
    a=p.parse_args()
    summarize(a.out,a.split)
