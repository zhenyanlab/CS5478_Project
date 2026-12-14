"""Compare pursuit and grip commands at identical times following the same loss of contact."""
import argparse
from pathlib import Path

import numpy as np
from contact_trigger_expert import fork, mp, prefix, st, write
from controllers.recovery.action_map import AIRBORNE_V3, hand_translation
from diagnose_truth_pursuit import run_observed
from evaluate_timed_intercept import run_case
from paired_random_releases import read
from post_loss import recovery_opening


def diagnose(job):
    out, root, paired, group = job
    with np.load(paired / "demonstrations" / f"{group}_retry.npz") as z:
        teacher, expected = z["actions"], z["post"]
    dest = out / "matched_checks"
    case = run_case((out, root, group, ["continuous_settled"]), split="train",
                    shared_first=teacher[0], checks_dir=dest)
    old = case["results"]["continuous_settled"]
    with np.load(dest / f"{group}_continuous_settled.npz") as z:
        base, baseline_post = z["actions"], z["post"]
    np.testing.assert_array_equal(baseline_post[:10], expected[:10])
    ticks, snaps, *_ = prefix(root / "train" / str(group))
    start = snaps[ticks[0]][0]
    def replay(moving, gripping):
        def command(s,j):
            action = moving[min(j, len(moving)-1)].copy()
            action[6] = gripping[min(j, len(gripping)-1),6]
            return action
        with recovery_opening(10):
            return run_observed(fork(start), command)
    caught, _, post = replay(teacher, teacher)
    assert caught
    np.testing.assert_array_equal(post, expected)
    n = min(len(teacher),len(base))
    diffs = []
    for j in range(n):
        a,b = [hand_translation(row[j], AIRBORNE_V3) for row in (teacher,base)]
        denom = np.linalg.norm(a)*np.linalg.norm(b)
        diffs.append(dict(ms=j*20,expert_v=a.tolist(),current_v=b.tolist(),expert_grip=float(teacher[j,6]),
                          current_grip=float(base[j,6]),direction_cos=float(a@b/denom) if denom>1e-8 else None,
                          speed_delta=float(np.linalg.norm(b)-np.linalg.norm(a))))
    return dict(group=group,baseline_caught=old["caught"],expert_ms=2*len(expected),timeline=diffs,
                expert_move_current_grip=replay(teacher,base)[0],current_move_expert_grip=replay(base,teacher)[0])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    out=p.parse_args().out
    paired=out.parent/"paired_decisions84"
    (out/"matched_checks").mkdir(parents=True,exist_ok=True)
    root=Path(read(paired/"scenes.json")["source"])
    ids=[r["group"] for r in read(paired/"manifest.json")["rows"] if r["label"]=="retry_only"]
    with mp.Pool(6,st.init,(mp.Lock(),)) as pool:
        rows=pool.map(diagnose,[(out,root,paired,g) for g in ids])
    write(out/"diagnosis.json",rows)
    print({k:sum(bool(r[k]) for r in rows) for k in ("baseline_caught","expert_move_current_grip","current_move_expert_grip")},flush=True)

