"""Restore the original cylinder, compare matched shapes, and train a pure RGB8 policy."""
import argparse,json,platform,shutil,sys
from pathlib import Path
from types import SimpleNamespace
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
import torch
import mujoco
from envs.simulation.ground_scene import CYL_R,CYL_M,CYL_HALF
from training.sphere_rescue import episode,SPHERE_CAMERA
from models.sphere_rescue_policy import SphereRescuePolicy,load_sphere_policy,VERSION
from scripts.stress_sphere_rescue import stratified_configs,RANGES
from scripts.train_visual_release import save,sha,train
from scripts.train_sphere_active_hold import evaluate


def build_manifest():
    overrides=dict(object_shape='cylinder',radius=CYL_R,mass=CYL_M,half_length=CYL_HALF,
                   object_rgba=[.15,.75,.35,1.])
    seeds=dict(train=20261312,validation=20261313,test=20261314)
    m=dict(version='held_cylinder_rescue_rgb8_v1',camera=SPHERE_CAMERA,input='eight RGB frames only',
           seeds=seeds,config_overrides=overrides,ranges=RANGES,shape_probe_seed=20261311,
           selection_rule='maximum validation full successes; prefer warm start on tie',
           fixed_properties='original cylinder diameter .036m, height .06m, mass .20kg, green; radius and mass are not randomized')
    for split,n in (('train',64),('validation',24),('test',32)):
        m[split]=[{**c,**overrides} for c in stratified_configs(seeds[split],n)]
    m['shape_probe']=[{**c,**overrides} for c in stratified_configs(m['shape_probe_seed'],32)]
    ids=[c['scene_id'] for s in ('train','validation','test','shape_probe') for c in m[s]]
    assert len(ids)==len(set(ids))
    return m


def shape_probe(out,m):
    summaries={}
    for shape in ('cylinder','sphere'):
        reports=[]
        folder=out/'shape_probe'/shape;folder.mkdir(parents=True)
        for cfg in m['shape_probe']:
            r,_,_=episode({**cfg,'object_shape':shape},vision=False,retain_examples=False,
                           output=folder/cfg['scene_id'])
            reports.append(r);save(folder/'episodes.json',reports)
            print(json.dumps(dict(phase='shape_probe',shape=shape,scene=cfg['scene_id'],success=r['success'])),flush=True)
        summaries[shape]=dict(trials=len(reports),successes=sum(r['success'] for r in reports),
            initially_held=sum(r['initial_bilateral'] for r in reports),actual_drops=sum(r['recovery_started'] for r in reports),
            post_recapture_failures=sum(not r['success'] and r['stable_grasp_s'] is not None for r in reports))
    save(out/'shape_comparison.json',dict(results=summaries,
        scope='same expert controller, diameter, mass, color, friction and disturbance configs; geometry/inertia differ. Not trained-policy performance.'))


def collect(out,m):
    reports=[];arrays={}
    for split in ('train','validation'):
        chunks={k:[] for k in ('images','proprio','times','y','scene')}
        for cfg in m[split]:
            dest=out/'teacher_attempts'/cfg['scene_id']
            r,examples,y=episode(cfg,output=dest)
            r['split']=split;reports.append(r);save(out/'demonstration_reports.json',reports)
            if examples:
                part={k:np.stack([e[k] for e in examples]) for k in ('images','proprio','times')}
                part.update(y=y,scene=np.array([cfg['scene_id']]*len(y)))
                assert len(y)==len(examples)
                np.savez_compressed(dest/'observations_and_teacher_labels.npz',**part)
                if r['success']:
                    for k,v in part.items():chunks[k].append(v)
            print(json.dumps(dict(phase='collect',split=split,scene=cfg['scene_id'],success=r['success'],examples=len(y))),flush=True)
        if not chunks['y']:raise RuntimeError(f'no accepted {split} demonstrations')
        arrays.update({split+'_'+k:np.concatenate(v) for k,v in chunks.items()})
    np.savez_compressed(out/'dataset.npz',**arrays)
    save(out/'dataset_summary.json',dict(attempted=len(reports),accepted=sum(r['success'] for r in reports),
        train_examples=len(arrays['train_y']),validation_examples=len(arrays['validation_y']),
        dataset_sha256=sha(out/'dataset.npz'),limitation='successful expert trajectories only; failures preserved separately'))


def run(out,baseline):
    if (out/'manifest.json').exists() or (out/'pipeline.json').exists():raise FileExistsError('preserve existing experiment')
    out.mkdir(parents=True,exist_ok=True);torch.set_num_threads(1)
    state=dict(completed=[],running=None,failed=None)
    def stage(name,fn):
        state['running']=name;save(out/'pipeline.json',state)
        try:result=fn()
        except Exception as exc:state['failed']=repr(exc);save(out/'pipeline.json',state);raise
        state['completed'].append(name);state['running']=None;save(out/'pipeline.json',state)
        return result
    m=build_manifest();save(out/'manifest.json',m)
    (out/'baseline').mkdir();shutil.copy2(baseline,out/'baseline/best.pt')
    save(out/'source_provenance.json',dict(baseline=str(baseline),checkpoint_sha256=sha(baseline),
        baseline_role='sphere-trained pure RGB8 policy; direct transfer is not the old numerical cylinder model'))
    hashes={}
    for folder,pattern in [(d,'*.py') for d in ('controllers','envs','models','training','data_generation','visualization','sensors','evaluation','scripts','tests')]+[('config','*.yaml')]:
        for path in (ROOT/folder).rglob(pattern):
            relative=path.relative_to(ROOT);dest=out/'source'/relative
            dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(path,dest);hashes[relative.as_posix()]=sha(path)
    save(out/'source_hashes.json',hashes)
    save(out/'environment.json',dict(python=sys.version,platform=platform.platform(),torch=torch.__version__,
        mujoco=mujoco.__version__,numpy=np.__version__,cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(0)))
    stage('shape_probe',lambda:shape_probe(out,m))
    stage('collect',lambda:collect(out,m))
    for name,init,lr in (('model',out/'baseline/best.pt',1e-4),('model_scratch',None,3e-4)):
        args=SimpleNamespace(out=out,model_dir=name,device='cuda',epochs=100,init_checkpoint=init,learning_rate=lr)
        stage('train_'+name,lambda a=args:train(a,model_class=SphereRescuePolicy,loader=load_sphere_policy,version=VERSION,camera=SPHERE_CAMERA))
    torch.set_num_threads(1)
    validation={}
    for name in ('baseline','model','model_scratch'):
        validation[name]=stage('validation_'+name,lambda d=name:evaluate(out,d,'validation','fixed'))
    selected='model' if validation['model']['successes']>=validation['model_scratch']['successes'] else 'model_scratch'
    save(out/'selection.json',dict(model_dir=selected,hold_mode='fixed',validation=validation,
        criterion=m['selection_rule']))
    save(out/'test_freeze.json',dict(model_dir=selected,model_sha256=sha(out/selected/'best.pt'),
        baseline_sha256=sha(out/'baseline/best.pt'),manifest_sha256=sha(out/'manifest.json'),source_hashes_sha256=sha(out/'source_hashes.json')))
    for controller,image_mode in (('learned','normal'),('learned','black'),('learned','repeat_latest'),('close_only','normal'),('expert','normal')):
        stage(f'test_{controller}_{image_mode}',lambda c=controller,i=image_mode:evaluate(out,selected,'test','fixed',controller=c,image_mode=i))
    stage('test_baseline',lambda:evaluate(out,'baseline','test','fixed'))
    from scripts.render_sphere_examples import render_examples
    from scripts.audit_sphere_experiment import audit
    stage('render',lambda:render_examples(out,'cuda'))
    stage('audit',lambda:audit(out))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--baseline',type=Path,required=True)
    a=p.parse_args();run(a.out,a.baseline)
