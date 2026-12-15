"""Read back every downloaded sample and measure actual hand positions at physical impacts."""
import argparse
from collections import Counter
import hashlib
from io import BytesIO
import json
from pathlib import Path
import time
from zipfile import ZipFile

import numpy as np

from audit_corrective_grasps import audit
from collect_random_positions import SPEED, measure, first_event, first_free
from pack_position_data import digest, read, write


def check_impact(r):
    s=r["strike"]
    angle,k=divmod(r["bucket"],3)
    assert 0<=angle<8 and angle<=s["heading_rad"]*4/np.pi<angle+1
    assert SPEED[k]<=s["speed"]<SPEED[k+1] and s["ball_mass_kg"]==.08
    assert -.40<=s["elevation_rad"]<.18 and -.027<=s["offset"]<.027 and -.045<=s["z_off"]<.005
    assert np.isfinite(r["impact_xyz"]).all() and np.isfinite(r["impact_velocity"]).all()
    assert np.linalg.norm(r["impact_velocity"])>=.012
    assert 1<=r["launches"]<=16 and 1<=r["releases"]<=r["launches"]
    assert 1<=r["trials"]<=6*r["releases"]


def verify_demo(d,r):
    check_impact(r)
    assert int(d["group"])==r["group"] and int(d["grams"])==80 and int(d["decision_step"])==0
    np.testing.assert_array_equal(d["impact_xyz"],r["impact_xyz"])
    np.testing.assert_array_equal(d["impact_velocity"],r["impact_velocity"])
    pre,approach,contacts=d["pre"],d["approach"],d["contacts"]
    assert len(pre)==10+r["delay"] and 0<=r["delay"]
    if r.get("crossing"):
        assert .4<r["impact_xyz"][0]<.52 and abs(r["impact_xyz"][1])<.09 and r["delay"]>=22
    else:
        assert r["delay"]<=30
    assert np.isfinite(pre).all() and np.isfinite(approach).all()
    assert (pre[:,6]>.999).all() and (approach[:,6]>.999).all()
    assert len(contacts)==10*len(approach) and not contacts[:,1].any()
    assert contacts[:,2].any() and not contacts[-10:,:2].any()
    assert int(np.argmax(contacts[:,2]))+1==r["hit_tick"] and contacts[:r["hit_tick"]-1,3].all()
    assert first_free(contacts)==r["release_tick"]==int(d["release_tick"])
    act,post,ap=d["actions"],d["post"],d["aperture"]
    n=len(act)
    assert first_event(post)==(len(post)-1,True) and 2*len(post)==r["catch_ms"]
    assert n==(len(post)+9)//10 and act.shape==(n,7) and np.isin(act[:,6],[-1.,1.]).all()
    assert np.isfinite(act).all() and np.abs(act).max()<=1 and np.isfinite(post).all()
    assert len(ap)==len(post)+1 and np.isfinite(ap).all()
    stats=measure(act,ap)
    assert stats and all(stats[k]==r[k] for k in stats) and len(stats["close_ms"]) in (1,2)
    assert bool(act[0,6]>0)==r["shared_first"]
    robot=d["robot"]
    assert robot.shape==(n,8,54) and np.isfinite(robot).all()
    np.testing.assert_array_equal(robot[1:,:-1],robot[:-1,1:])
    np.testing.assert_allclose(robot[1:,-1,27:34],act[:-1],atol=1.e-6)
    np.testing.assert_array_equal(d["indices"],np.arange(n)[:,None]+np.arange(8))
    assert len(d["times"])==n+7
    np.testing.assert_allclose(np.diff(d["times"]),.02,rtol=0,atol=1e-8)
    rgb=d["frames"]
    assert rgb.shape==(n+7,256,256,3) and rgb.dtype==np.uint8
    assert np.all(np.ptp(rgb,axis=(1,2,3))>10)
    assert np.all(np.any(rgb[1:]!=rgb[:-1],axis=(1,2,3)))
    # Older packages do not have post-action observations. If any are
    # present, require the complete catch and the full follow-up interval.
    if any(k.startswith("outcome_") for k in d):
        outcome=d["outcome_frames"]
        assert outcome.shape==(51,256,256,3) and outcome.dtype==np.uint8
        assert np.all(np.ptp(outcome,axis=(1,2,3))>10)
        np.testing.assert_array_equal(d["outcome_ms"],2*len(post)+20*np.arange(51))
        np.testing.assert_array_equal(d["outcome_action_ms"],20*(n+np.arange(50)))
        trace=d["outcome_contacts"]
        assert trace.shape==(501,4) and trace[0,3] and not trace[0,1]
        np.testing.assert_array_equal(trace[0],post[-1])
        hold=d["outcome_actions"]
        assert hold.shape==(50,7) and np.isfinite(hold).all() and np.abs(hold).max()<=1
        assert d["outcome_qpos"].shape==(51,len(d["release_qpos"]))
        assert np.isfinite(d["outcome_qpos"]).all()
        assert d["trace_width_mm"].shape==(len(post)+500,)
        np.testing.assert_allclose(d["trace_width_mm"][:len(post)],ap[1:],atol=1e-5)
    release=np.r_[d["release_qpos"],d["release_qvel"]]
    assert np.isfinite(release).all()
    return dict(steps=n,release_hash=hashlib.sha256(release.tobytes()).hexdigest())


def check_file(path,part):
    assert path.stat().st_size==part["size"] and digest(path)==part["sha256"]
    with ZipFile(path) as z:
        rows=json.loads(z.read("manifest.json"))
        assert len(rows)==part["paths"]
        wins=[r for r in rows if r["success"]]
        assert len(wins)==part["successes"] and sum(len(r["close_ms"])==2 for r in wins)==part["double"]
        expected=["manifest.json"]
        for r in wins:
            g=r["group"]
            expected.extend([f"start/{g}.npz",f"demos/{g}.npz"])
            with np.load(BytesIO(z.read(f"start/{g}.npz"))) as start:
                state=start["state"]
                assert np.isfinite(state).all() and start["warm"].shape==(10,7)
                r["start_hash"]=hashlib.sha256(state.tobytes()).hexdigest()
            with np.load(BytesIO(z.read(f"demos/{g}.npz"))) as d:
                r.update(verify_demo(d,r))
        assert sorted(z.namelist())==sorted(expected)
    return rows


def spatial(rows):
    xyz=np.asarray([r["impact_xyz"] for r in rows])
    velocity=np.asarray([r["impact_velocity"] for r in rows])
    signs=(velocity>0).astype(int)@np.array([4,2,1])
    # Fixed world-space boundaries in metres, independent of measured quantiles.
    edges=[[.40,.52],[-.09,.09],[.46,.54]]
    cells=np.stack([np.searchsorted(e,v) for e,v in zip(edges,xyz.T)],axis=1)
    grid=np.bincount(cells@np.array([9,3,1]),minlength=27)
    return dict(min_xyz=xyz.min(0).tolist(),max_xyz=xyz.max(0).tolist(),
                p05_p50_p95_xyz=np.percentile(xyz,[5,50,95],axis=0).tolist(),
                region_edges_m=edges,region_counts=grid.reshape(3,3,3).tolist(),
                occupied_regions=int((grid>0).sum()),least_populated=int(grid.min()),
                velocity_octants=np.bincount(signs,minlength=8).tolist(),
                hand_speed_p05_p50_p95=np.percentile(np.linalg.norm(velocity,axis=1),[5,50,95]).tolist())


def summarize(rows,prior,quota):
    ids=[r["group"] for r in rows]
    assert len(ids)==len(set(ids)) and prior.isdisjoint(ids)
    wins=[r for r in rows if r["success"]]
    assert len(wins)==24*quota and Counter(r["bucket"] for r in wins)==Counter({i:quota for i in range(24)})
    for key in ("impact_xyz","strike","start_hash","release_hash"):
        assert len({json.dumps(r[key],sort_keys=True) for r in wins})==len(wins)
    doubles=[r for r in wins if len(r["close_ms"])==2]
    return dict(paths=len(rows),launches=sum(r["launches"] for r in rows),
                trials=sum(r["trials"] for r in rows),successes=len(wins),double=len(doubles),
                single=len(wins)-len(doubles),first_open=sum(not r["shared_first"] for r in wins),
                windows=sum(r["steps"] for r in wins),each_direction_speed=quota,
                double_by_bucket=[sum(r["bucket"]==i for r in doubles) for i in range(24)],
                xyz=spatial(wins),double_xyz=spatial(doubles),
                catch_ms_percentiles=np.percentile([r["catch_ms"] for r in wins],[0,25,50,75,100]).tolist())


def monitor(dest):
    previous=set()
    old=audit(dest.parent,prior_groups=previous)
    prior_scenes=old["total_scenes"]
    prior_records=old["total_records"]
    prior_retries=old["old_retry_records"]+old["new_records"]
    prior_retry_scenes=old["retry_scenes"]
    prior_double=old["double_reclosures"]
    for tag in ("retry_expansion90","retry_expansion91"):
        base=dest.parent/tag
        assert digest(base/"corrections.zip")==read(base/"verified_batch.json")["sha256"]
        with ZipFile(base/"corrections.zip") as z:
            old_rows=json.loads(z.read("manifest.json"))["rows"]
        assert previous.isdisjoint(r["group"] for r in old_rows)
        previous.update(r["group"] for r in old_rows)
        hits=[r for r in old_rows if r["success"]]
        prior_scenes+=len(hits);prior_records+=len(hits);prior_retries+=len(hits);prior_retry_scenes+=len(hits)
        prior_double+=sum(len(r["close_ms"])==2 for r in hits)
    checked={}
    while True:
        done=True
        for side in ("local","remote"):
            idx=dest/f"{side}.json"
            if not idx.exists():
                done=False
                continue
            catalog=read(idx)
            done=done and catalog["done"]
            for part in catalog["parts"]:
                name=part["name"]
                if name not in checked:
                    rows=check_file(dest/name,part)
                    for row in rows:
                        row["shard"]=name
                    checked[name]=(part["sha256"],rows)
                    print(name,len(rows),"paths verified",flush=True)
                assert checked[name][0]==part["sha256"]
        all_rows=[r for name in sorted(checked) for r in checked[name][1]]
        if done and (dest/"sync.json").exists():
            assert read(dest/"sync.json")["shards"]==len(checked)
            break
        write(dest/"validation_progress.json",dict(parts=len(checked),paths=len(all_rows),
                                               verified=sum(r["success"] for r in all_rows)))
        time.sleep(12)
    summary=summarize(all_rows,previous,420)
    wins=[r for r in all_rows if r["success"]]
    summary["cumulative"]=dict(records=prior_records+len(wins),scenes=prior_scenes+len(wins),
                               retries=prior_retries+len(wins),retry_scenes=prior_retry_scenes+len(wins),
                               double=prior_double+summary["double"])
    summary["size_bytes"]=sum((dest/name).stat().st_size for name in checked)
    summary["shards"]=len(checked)
    write(dest/"training_index.json",wins)
    write(dest/"audit.json",summary)
    write(dest/"validation_progress.json",dict(parts=len(checked),paths=len(all_rows),verified=len(wins),done=True))
    print(summary)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest",type=Path)
    monitor(parser.parse_args().dest)
