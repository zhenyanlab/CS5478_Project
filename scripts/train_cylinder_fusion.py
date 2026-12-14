"""Pilot: actual state/vision fusion, with RGB-only baseline on unseen matched scenes."""
import argparse,json,sys,shutil,time
from pathlib import Path
from types import SimpleNamespace
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
import torch
from training.cylinder_fusion import episode,GEOMETRY_NAMES
from training.sphere_rescue import episode as image_episode,SPHERE_CAMERA
from scripts.train_original_cylinder import build_manifest,collect
from scripts.stress_sphere_rescue import stratified_configs
from scripts.train_visual_release import save,sha,train
from models.sphere_rescue_policy import load_sphere_policy
from models.cylinder_fusion_policy import CylinderFusionPolicy,initialize_from_image_policy,load_cylinder_fusion_policy,VERSION
from unittest.mock import patch


def manifest():
    parent=build_manifest()
    return dict(version=VERSION,camera=SPHERE_CAMERA,train=parent['train'][:32],validation=parent['validation'][:12],
        test=[{**c,**parent['config_overrides']} for c in stratified_configs(20261324,16)],
        input='8 consecutive 512 RGB captures, each -> global128 + crop128; 48 robot/action + 12 2-D geometry values at each time',
        geometry_names=GEOMETRY_NAMES,hold_mode='fixed',selection='minimum heldout validation imitation MSE over 100 epochs',
        limitation='16-scene pilot, fixed original green cylinder; color/state/crop changes bundled, not a causal state-only comparison',
        ablations='black images before segmentation; repeat latest derived views+geometry, keep state sequence; state_mean replaces only first48 with train mean')


def evaluate(out,group,*,mode='normal',baseline=False,state_mean=False,controller='learned',split='test'):
    folder=out/group
    if folder.exists():raise FileExistsError(folder)
    folder.mkdir();reports=[];durations=[]
    model=predict=None
    path=out/('baseline/best.pt' if baseline else 'model/best.pt')
    if controller=='learned':
        model,predict,_=(load_sphere_policy if baseline else load_cylinder_fusion_policy)(path,'cuda')
    def infer(features):
        if state_mean:
            features={**features,'proprio':features['proprio'].copy()}
            features['proprio'][:,:48]=model.mean[:48].detach().cpu().numpy()
        started=time.perf_counter();result=predict(features);durations.append((time.perf_counter()-started)*1000)
        return result
    configs=json.loads((out/'manifest.json').read_text())[split]
    for cfg in configs:
        r,_,_=(image_episode if baseline or controller=='expert' else episode)(cfg,controller,
            policy=infer if predict else None,image_mode=mode,vision=controller=='learned',
            output=folder/cfg['scene_id'],retain_examples=False)
        reports.append(r);save(folder/'episodes.json',reports)
        print(json.dumps(dict(phase=group,scene=cfg['scene_id'],success=r['success'])),flush=True)
    result=dict(successes=sum(r['success'] for r in reports),trials=len(reports),actual_drops=sum(r['recovery_started'] for r in reports),
        checkpoint_sha256=sha(path) if predict else None,predict_ms_p50=float(np.median(durations)) if durations else None,
        scope='simulation time; capture and inference latency not injected into physics')
    save(folder/'summary.json',result);return result


def audit(out):
    import csv
    from training.controlled_release import accepted
    verified=0;summary={}
    for folder in out.iterdir():
        if not (folder/'episodes.json').exists():continue
        reports=json.loads((folder/'episodes.json').read_text());summary[folder.name]=json.loads((folder/'summary.json').read_text())
        for r in reports:
            assert r['success']==bool(accepted(r) and r['fault_start_s'] is not None)
            rows=list(csv.DictReader((folder/r['config']['scene_id']/'contacts.csv').open()))
            assert len(rows)==r['physics_steps']
            assert sum(int(x['ground_contacts'])>0 for x in rows)==r['ground_samples']
            if r['success']:
                trailing=0
                for x in reversed(rows):
                    if int(x['bilateral'])!=1:break
                    trailing+=1
                assert trailing*.002>=12 and r['ground_samples']==0 and r['free_before_recovery_s']>=.02
            if r['controller']=='learned':assert r['teacher_executions']==0
            verified+=1
    data=np.load(out/'dataset.npz');assert data['train_proprio'].shape[-1]==60
    assert not set(data['train_scene'])&set(data['validation_scene'])
    np.testing.assert_allclose(np.diff(data['train_times'],axis=-1),.02,atol=1e-8,rtol=0)
    model,predict,_=load_cylinder_fusion_policy(out/'model/best.pt','cpu');torch.set_num_threads(1)
    images=torch.as_tensor(data['validation_images'][:8]);state=torch.as_tensor(data['validation_proprio'][:8])
    with torch.inference_mode():
        normal=model(images,state);masked=state.clone();masked[:,:,:48]=model.mean[:48]
        color=state.clone();color[:,:,48:]=model.mean[48:]
        state_effect=float((normal-model(images,masked)).abs().mean())
        color_effect=float((normal-model(images,color)).abs().mean())
    assert state_effect>1e-6 and color_effect>1e-6
    frozen=json.loads((out/'test_freeze.json').read_text())
    assert sha(out/'model/best.pt')==frozen['model_sha256'] and sha(out/'manifest.json')==frozen['manifest_sha256']
    for path,h in json.loads((out/'source_hashes.json').read_text()).items():assert sha(out/'source'/path)==h
    result=dict(verified_physical_traces=verified,summaries=summary,state_action_effect=state_effect,geometry_action_effect=color_effect,
        parameters=sum(p.numel() for p in model.parameters()),checkpoint_sha256=sha(out/'model/best.pt'))
    save(out/'audit.json',result);print(json.dumps(result),flush=True)


def run(out,baseline):
    if out.exists():raise FileExistsError('preserve experiment directory')
    out.mkdir(parents=True);torch.set_num_threads(1)
    state=dict(completed=[],running=None,failed=None)
    def stage(name,fn):
        state['running']=name;save(out/'pipeline.json',state)
        try:result=fn()
        except Exception as exc:state['failed']=repr(exc);save(out/'pipeline.json',state);raise
        state['completed'].append(name);state['running']=None;save(out/'pipeline.json',state);return result
    save(out/'manifest.json',manifest());(out/'baseline').mkdir();shutil.copy2(baseline,out/'baseline/best.pt')
    hashes={}
    for directory in ('controllers','envs','models','training','data_generation','visualization','sensors','evaluation','scripts','tests','config'):
        for f in (ROOT/directory).rglob('*'):
            if f.suffix not in ('.py','.yaml'):continue
            rel=f.relative_to(ROOT);dest=out/'source'/rel;dest.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(f,dest);hashes[rel.as_posix()]=sha(f)
    save(out/'source_hashes.json',hashes)
    import mujoco,platform
    save(out/'environment.json',dict(python=sys.version,platform=platform.platform(),torch=torch.__version__,mujoco=mujoco.__version__,gpu=torch.cuda.get_device_name(0)))
    def collection():
        with patch('scripts.train_original_cylinder.episode',episode):collect(out,manifest())
    stage('collect',collection)
    def initialize():
        old,_,_=load_sphere_policy(out/'baseline/best.pt','cpu')
        model=initialize_from_image_policy(CylinderFusionPolicy(),old)
        torch.save(dict(version=VERSION,model=model.state_dict()),out/'initial.pt')
    stage('initialize',initialize)
    args=SimpleNamespace(out=out,model_dir='model',device='cuda',epochs=100,init_checkpoint=out/'initial.pt',learning_rate=1e-4)
    stage('train',lambda:train(args,model_class=CylinderFusionPolicy,loader=load_cylinder_fusion_policy,version=VERSION,camera=SPHERE_CAMERA))
    torch.set_num_threads(1)
    stage('validation',lambda:evaluate(out,'validation_normal',split='validation'))
    save(out/'test_freeze.json',dict(model_sha256=sha(out/'model/best.pt'),baseline_sha256=sha(out/'baseline/best.pt'),
        manifest_sha256=sha(out/'manifest.json'),dataset_sha256=sha(out/'dataset.npz')))
    for name,kwargs in (('test_normal',{}),('test_black',dict(mode='black')),('test_repeat_latest',dict(mode='repeat_latest')),
        ('test_state_mean',dict(state_mean=True)),('test_baseline',dict(baseline=True)),('test_expert',dict(controller='expert'))):
        stage(name,lambda n=name,k=kwargs:evaluate(out,n,**k))
    stage('audit',lambda:audit(out))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--baseline',type=Path,required=True)
    a=p.parse_args();run(a.out,a.baseline)
