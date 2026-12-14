"""Independent end-to-end spot check from packaged start states, without the collection folders."""
import argparse
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
import collect_random_positions as collector

from collect_random_positions import (contact_row, fast_contact, first_event, history, measure, mp,
                                      physical_replay, pose, restore, st, visual_replay)
from pack_position_data import write
from strict_airborne_data import airborne_ms
from verify_position_data import verify_demo


def replay(archive,row,folder):
    g=row["group"]
    (folder/"start.npz").write_bytes(archive.read(f"start/{g}.npz"))
    with np.load(BytesIO(archive.read(f"demos/{g}.npz"))) as d:
        verify_demo(d,row)
        pre,commands,tick=d["pre"],d["approach"],row["release_tick"]
        contacts,post,cmd=d["contacts"],d["post"],d["actions"]
        s,_,_=restore(folder)
        counts=[]
        def check(sim):
            fast=fast_contact(sim)
            precise=contact_row(sim)
            assert fast==precise
            counts.append(precise)
        for u in pre:
            st.step_legal(s,u,after_substep=check)
        assert all(c[3] and not c[1] and not c[2] for c in counts)
        st.launch_ball(s,**row["strike"])
        assert abs(s.model.body_mass[s.ball_body]-.08)<1e-12
        observed=[]
        def monitor(sim):
            check(sim)
            observed.append(counts[-1])
            if len(observed)==row["hit_tick"]:
                point,velocity=pose(sim)
                np.testing.assert_allclose(point,row["impact_xyz"],atol=1e-8)
                np.testing.assert_allclose(velocity,row["impact_velocity"],atol=1e-8)
        for u in commands:
            st.step_legal(s,u,after_substep=monitor)
        np.testing.assert_array_equal(observed,contacts)
        snaps=history(folder,pre,commands,row["strike"],contacts,tick)
        initial=snaps[tick][0]
        np.testing.assert_allclose(initial.data.qpos,d["release_qpos"],rtol=0,atol=1e-8)
        np.testing.assert_allclose(initial.data.qvel,d["release_qvel"],rtol=0,atol=1e-8)
        aperture,gap=physical_replay(initial,cmd,post,True)
        np.testing.assert_allclose(aperture,d["aperture"],atol=1e-6)
        assert abs(gap-row["max_gap_mm"])<1e-6
        assert first_event(post)==(len(post)-1,True)
        assert measure(cmd,aperture)["close_ms"]==row["close_ms"]
        # The first render of an OpenGL context has slightly different shading.
        # Reproduce either collection state, keeping the same per-frame tolerance.
        errors=[]
        first_context=collector._renderer is None
        for fresh in (first_context,not first_context):
            if fresh and collector._renderer is not None:
                collector._renderer.close()
                collector._renderer=None
            demo=visual_replay(snaps,tick,cmd,post)
            np.testing.assert_allclose(demo["robot"],d["robot"],atol=1e-5)
            diff=np.abs(demo["frames"].astype(np.int16)-d["frames"]).mean(axis=(1,2,3))
            errors.append(float(diff.max()))
            if errors[-1]<=.05:
                break
        assert errors[-1]<=.05,(g,errors)
        return dict(group=g,bucket=row["bucket"],free_ms=airborne_ms(contacts,post,tick),
                    gap_mm=gap,frames=len(demo["frames"]),mean_pixel_error=float(diff.mean()),
                    first_context=fresh,max_frame_errors=errors,
                    approach_checks=len(counts),catch_ms=2*len(post))


def check(dest,sides):
    st.init(mp.Lock())
    for side in sides:
        checked=[]
        with TemporaryDirectory() as tmp:
            for source in sorted(dest.glob(side+"_*.zip")):
                with ZipFile(source) as z:
                    for r in json.loads(z.read("manifest.json")):
                        if not r["success"] or any(q["bucket"]==r["bucket"] for q in checked):
                            continue
                        record=replay(z,r,Path(tmp))
                        checked.append(dict(shard=source.name,**record))
                        if len(checked)==24:
                            break
                if len(checked)==24:
                    break
        assert len(checked)==24
        write(dest/f"replay_{side}.json",checked)
        print(side,len(checked),max(r["mean_pixel_error"] for r in checked),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("dest",type=Path)
    p.add_argument("sides",nargs="+")
    args=p.parse_args()
    check(args.dest,args.sides)
