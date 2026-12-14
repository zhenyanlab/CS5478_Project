import csv
import numpy as np
import pytest
import mujoco

from envs.simulation.sphere_drop_scene import make_sphere_sim
from training.sphere_rescue import episode,curriculum

CFG=dict(z=.67,radius=.022,mass=.08,fault_step=35,carry_velocity=[.005,0.,0.])


@pytest.fixture(scope="module")
def demo(tmp_path_factory):
    path=tmp_path_factory.mktemp("sphere_rescue")
    result=episode(CFG,output=path)
    return path,result


def test_task_object_is_physical_sphere():
    sim,_=make_sphere_sim(.022,.08)
    assert sim.model.geom_type[sim.ids.object_geom]==mujoco.mjtGeom.mjGEOM_SPHERE
    assert sim.model.geom_size[sim.ids.object_geom][0]==pytest.approx(.022)
    assert sim.mass==pytest.approx(.08)
    np.testing.assert_allclose(sim.model.body_inertia[sim.ids.object_body],.4*.08*.022**2)
    assert np.linalg.norm(sim.data.xpos[sim.ball_body]-sim.data.xpos[sim.ids.object_body])>3


def test_random_time_fault_then_strict_rescue(demo):
    path,(report,examples,y)=demo
    assert report["success"] and report["continuous_bilateral_s"]>=12
    assert report["fault_start_s"]==pytest.approx(CFG["fault_step"]*.02)
    assert report["fault_start_s"]<report["first_detachment_s"]<report["recovery_start_s"]
    assert .02<=report["reaction_delay_s"]<=.04
    assert report["rescue_to_stable_grasp_s"]<.3
    assert y.shape[1]==4 and len(y)==len(examples)
    np.testing.assert_array_equal(y[:2,3],[-1,-1])
    assert (y[2:,3]==1).all()
    # Hidden actuator fault must not appear as an issued open command in history.
    assert examples[0]["proprio"][-1,-1]==1
    assert examples[0]["images"].shape==(8,128,128,3)
    rows=list(csv.DictReader((path/"contacts.csv").open()))
    np.testing.assert_allclose(np.diff([float(r["t"]) for r in rows]),.002,atol=1e-9)
    assert all(int(r["ground_contacts"])==0 for r in rows)
    assert report["image_captures"]>500  # camera continues during 12s holding


def test_learned_moves_and_gripper_without_teacher(monkeypatch,demo):
    def forbidden(*a,**kw):raise AssertionError("expert used during inference")
    monkeypatch.setattr("training.sphere_rescue.sphere_teacher",forbidden)
    commands=iter(demo[1][2])
    report,_,y=episode(CFG,"learned",policy=lambda _:next(commands))
    assert report["success"] and len(y)==0


@pytest.mark.parametrize("probability",[0.,1.])
def test_mixed_collection_labels_teacher_but_records_executed_source(demo,probability):
    commands=iter(demo[1][2])
    def student(features):
        assert probability==0.  # pure teacher mixing must never invoke student
        return next(commands)
    report,examples,labels=episode(CFG,"mixed",policy=student,teacher_probability=probability,mixture_seed=812)
    assert report["success"]
    np.testing.assert_array_equal(labels,demo[1][2])
    assert len(labels)==len(examples)
    assert report["teacher_executions"]==int(probability)*len(labels)
    assert report["student_executions"]==int(1-probability)*len(labels)


def test_sphere_camera_contains_ball_away_from_frame_edges():
    # Regression: the inherited cylinder camera clipped the ball at the top.
    # Use the randomized task setup (including friction initialization), rather
    # than the earlier narrow calibration fixture with a different arm pose.
    from scripts.stress_sphere_rescue import stratified_configs
    _,examples,_=episode(stratified_configs(20261221,64)[0])
    image=examples[0]["images"][-1].astype(float)
    red,green,blue=image.transpose(2,0,1)
    yy,xx=np.where((red>100)&(red>green*1.3)&(green>blue*1.5)&(red>blue*2))
    assert len(xx)>=8
    assert xx.min()>4 and xx.max()<123 and yy.min()>4 and yy.max()<123


def test_later_slip_reenters_rescue_with_fresh_images():
    from scripts.stress_sphere_rescue import stratified_configs
    report,examples,y=episode(stratified_configs(20261209,32)[0])
    assert len(report["recovery_events"])>=2
    assert not report["success"] and report["ground_samples"]>0
    # A known hard failure is retained; starting another attempt is not success.
    second=report["simulation_start_time"]+report["recovery_events"][1]
    later=[e for e in examples if e["times"][-1]>=second-1e-8]
    assert later and len(y)==len(examples)
    assert report["image_captures"]>len(examples)+100
    np.testing.assert_allclose(np.diff(later[0]["times"]),.02,atol=1e-8,rtol=0)


def test_close_only_fails_and_fault_time_varies():
    reports=[]
    for step in (30,60):
        r,_,_=episode({**CFG,"fault_step":step},"close_only",vision=False)
        assert not r["success"] and r["ground_samples"]>0
        assert r["recovery_started"] and r["free_before_recovery_s"]>=.02
        reports.append(r)
    assert reports[1]["recovery_start_s"]-reports[0]["recovery_start_s"]==pytest.approx(.6)
    cfgs=curriculum(13101,32)
    assert len({c["fault_step"] for c in cfgs})>10


def test_sphere_checkpoint_has_four_actions(tmp_path):
    import torch
    from models.sphere_rescue_policy import SphereRescuePolicy,load_sphere_policy,VERSION
    torch.set_num_threads(1)
    model=SphereRescuePolicy().eval()
    assert sum(p.numel() for p in model.parameters())==1178852
    features=dict(images=np.zeros((8,128,128,3),np.uint8),proprio=np.zeros((8,34),np.float32))
    path=tmp_path/"sphere.pt"
    torch.save(dict(version=VERSION,model=model.state_dict()),path)
    _,predict,_=load_sphere_policy(path)
    with torch.inference_mode():
        expected=model(torch.tensor(features["images"])[None],torch.tensor(features["proprio"])[None])[0].numpy().clip(-1,1)
    np.testing.assert_array_equal(predict(features),expected)
    with torch.inference_mode():
        # Even NaNs/changed previous commands cannot enter the pure-image path.
        perturbed=model(torch.tensor(features["images"])[None],torch.full((1,8,34),float("nan")))[0].numpy().clip(-1,1)
    np.testing.assert_array_equal(perturbed,expected)


def test_visual_hold_keeps_querying_and_no_teacher_at_inference(tmp_path,monkeypatch):
    import json
    cfg={**CFG,"hold_mode":"visual","hold_sample_stride":25}
    teacher,examples,labels=episode(cfg,output=tmp_path)
    assert teacher["success"] and teacher["policy_steps"]>500
    assert 20<len(examples)<80 and len(labels)==len(examples)
    assert examples[-1]["times"][-1]-examples[0]["times"][-1]>11
    actions=json.loads((tmp_path/"actions.json").read_text())
    commands=iter(np.array(a["requested"])[[0,1,2,6]] for a in actions if a.get("source")=="expert")
    def forbidden(*a,**kw):raise AssertionError("teacher leaked into visual hold")
    monkeypatch.setattr("training.sphere_rescue.sphere_teacher",forbidden)
    learned,retained,y=episode(cfg,"learned",policy=lambda _:next(commands),retain_examples=False)
    assert learned["success"] and learned["student_executions"]>500
    assert learned["teacher_executions"]==0 and retained==[] and len(y)==0
    assert learned["policy_steps"]==teacher["policy_steps"]
