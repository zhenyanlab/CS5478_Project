"""Replay saved test actions in both cameras and check the visible robot silhouette."""
import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from moving_dataset import fork, hold_action, mp, st
from post_loss import recovery_opening
from train_moving import rebuild, SPHERE_CAMERA
from training.full_arm_camera import FULL_ARM_CAMERA
from training.whole_frame import WholeHistory256


def measure(sensor, sim, robot_geoms):
    renderer = sensor.renderer
    renderer.enable_segmentation_rendering()
    try:
        seg = renderer.render()
    finally:
        renderer.disable_segmentation_rendering()
    ids = seg[:, :, 0]
    is_geom = seg[:, :, 1] == int(mujoco.mjtObj.mjOBJ_GEOM)
    y, x = np.where(is_geom & np.isin(ids, robot_geoms))
    margin = min(x.min(), y.min(), 511 - x.max(), 511 - y.max()) / 2
    cy, cx = np.where(is_geom & (sim.model.geom_bodyid[ids.clip(0,sim.model.ngeom-1)] == sim.ids.object_body))
    width = (np.ptp(cx) + 1) / 2 if len(cx) else 0
    return float(margin), float(width), bool(len(cx) and min(cx.min(),cy.min(),511-cx.max(),511-cy.max()) > 0)


def preview(root, pilot, out, row):
    g, k = row['group'], row['id']
    p = root / 'test' / str(g)
    case = json.loads((p / 'cases.json').read_text())[k]
    with np.load(p / f'{k}.npz') as z:
        pre, q, contacts = z['pre'], z['q'], z['contacts']
    with np.load(pilot / 'actions_256' / f'fresh_{g}_{k}.npz') as z:
        post = z['actions']
    init, warm = rebuild(p)
    sim = fork(init)
    prev = hold_action(1)
    hit = sim.data.time + .02*len(warm) + (1 + np.flatnonzero(contacts[:,2])[0]) * sim.model.opt.timestep
    bodies = [sim.model.body(name).id for name in [*(f'link{i}' for i in range(8)), 'hand','left_finger','right_finger']]
    geoms = np.flatnonzero(np.isin(sim.model.geom_bodyid, bodies))
    sensors = [WholeHistory256(camera=cam) for cam in (SPHERE_CAMERA,FULL_ARM_CAMERA)]
    metrics = [[], []]
    frames = []
    def capture():
        t = int(round(1000 * (sim.data.time - hit)))
        for i, sensor in enumerate(sensors):
            sensor.capture(sim, prev)
            metrics[i].append(measure(sensor, sim, geoms))
        if -40 < t <= 120:
            frames.append((t, sensors[1].frames[-1].copy()))
    try:
        for a in warm:
            if sim.data.time >= hit - .040:
                capture()
            st.step_legal(sim,a)
            prev = a
        st.launch_ball(sim, **case['spec'])
        assert abs(sim.model.body_mass[sim.ball_body] - .08) < 1e-10
        for a in pre:
            capture()
            st.step_legal(sim, a)
            prev = a
        np.testing.assert_allclose(sim.data.qpos, q, atol=1e-8, rtol=0)
        with recovery_opening(10):
            for a in post:
                capture()
                st.step_legal(sim, a)
                prev = a
    finally:
        for sensor in sensors:
            sensor.close()
    assert len(frames) == 8 and np.all(np.diff([t for t, _ in frames]) == 20)
    board = Image.new('RGB', (1024,568), '#192330')
    draw = ImageDraw.Draw(board)
    font = ImageFont.truetype('C:/Windows/Fonts/arial.ttf',17)
    for i, (t, frame) in enumerate(frames):
        x, y = i % 4 * 256, i // 4 * 284
        board.paste(Image.fromarray(frame), (x,y))
        draw.text((x+9,y+260),f'{i+1}     {t:+d} ms',font=font,fill='white')
    board.save(out / f'full_{g}_{k}.png')
    result = {}
    for name, data in zip(('near','full'),metrics):
        margin, width, interior = np.asarray(data).T
        result[name] = dict(frames=len(data), min_arm_margin_px=float(min(margin)),
            cylinder_inside_frames=int(sum(interior)),median_visible_cylinder_width_px=float(np.median(width[width>0])))
    assert result['full']['min_arm_margin_px'] >= 4, (g,k,result)
    return result


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    for key in ('root','pilot','out'):
        ap.add_argument(key,type=Path)
    args = ap.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    st.init(mp.Lock())
    rows = json.loads((args.root / 'primary2000.json').read_text())[:3]
    report = {f"{r['group']}_{r['id']}": preview(args.root,args.pilot,args.out,r) for r in rows}
    (args.out / 'coverage.json').write_text(json.dumps(report,indent=2))
    print(report)
