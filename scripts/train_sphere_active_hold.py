"""Reproducible continuous RGB8 holding experiment, with a fresh final test split."""
import argparse
import json
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
import torch
from models.sphere_rescue_policy import load_sphere_policy, SphereRescuePolicy, VERSION as POLICY_VERSION
from training.sphere_rescue import episode, VERSION, SPHERE_CAMERA
from scripts.stress_sphere_rescue import stratified_configs, RANGES
from scripts.train_visual_release import save, sha, train


def build_manifest(parent):
    groups=[g for g in parent['sampling_groups'] if g['split']=='train']
    groups+= [dict(split='train',role='continuous_expert',seed=20261291,count=48,
                   overrides=dict(hold_mode='visual',hold_sample_stride=25)),
              dict(split='validation',role='continuous_expert',seed=20261292,count=24,
                   overrides=dict(hold_mode='visual',hold_sample_stride=25)),
              dict(split='test',role='held_out',seed=20261293,count=32)]
    manifest=dict(version=VERSION,camera=SPHERE_CAMERA,input='eight RGB frames only',ranges=RANGES,
                  sampling_groups=groups,train=[],validation=[],test=[],
                  selection_rule='highest validation success among candidate visual and fixed; prefer visual on tie',
                  training_plan=dict(epochs=100,learning_rate=1e-4,init='baseline/best.pt'))
    for group in groups:
        configs=group.get('configs') if 'configs' in group else stratified_configs(group['seed'],group['count'])
        manifest[group['split']].extend({**c,**group.get('overrides',{})} for c in configs)
    assert manifest['train'][:len(parent['train'])]==parent['train']
    ids=[c['scene_id'] for split in ('train','validation','test') for c in manifest[split]]
    assert len(ids)==len(set(ids))
    return manifest


def collect(out,source):
    if (out/'manifest.json').exists():raise FileExistsError('collection already exists')
    parent=json.loads((source/'manifest.json').read_text())
    manifest=build_manifest(parent);save(out/'manifest.json',manifest)
    shutil.copy2(source/'retired_test_reports.json',out/'retired_test_reports.json')
    (out/'baseline').mkdir();shutil.copy2(source/'baseline/best.pt',out/'baseline/best.pt')
    save(out/'source_provenance.json',dict(source=str(source),manifest_sha256=sha(source/'manifest.json'),
        dataset_sha256=sha(source/'dataset.npz'),checkpoint_sha256=sha(out/'baseline/best.pt'),
        reuse='previous training split only; previous validation and test excluded'))
    with np.load(source/'dataset.npz') as data:
        chunks={k:[data['train_'+k]] for k in ('images','proprio','times','y','scene')}
    reports=[r for r in json.loads((source/'demonstration_reports.json').read_text()) if r['split']=='train']
    for report in reports:
        sid=report['config']['scene_id']
        shutil.copytree(source/'teacher_attempts'/sid,out/'teacher_attempts'/sid,
                        ignore=shutil.ignore_patterns('*.npz','*.mp4','*.png'))
    arrays={}
    for split in ('train','validation'):
        if split=='validation':chunks={k:[] for k in chunks}
        configs=manifest[split][len(parent['train']):] if split=='train' else manifest[split]
        for cfg in configs:
            dest=out/'teacher_attempts'/cfg['scene_id']
            report,examples,y=episode(cfg,output=dest)
            report.update(split=split,collection_role='continuous_expert')
            reports.append(report);save(out/'demonstration_reports.json',reports)
            part={k:np.stack([e[k] for e in examples]) for k in ('images','proprio','times')} if examples else {}
            if part:
                part.update(y=y,scene=np.array([cfg['scene_id']]*len(y)))
                assert len(y)==len(examples)
                np.savez_compressed(dest/'observations_and_teacher_labels.npz',**part)
                if report['success']:
                    for k,v in part.items():chunks[k].append(v)
            print(json.dumps(dict(phase='collect',scene=cfg['scene_id'],success=report['success'],samples=len(y))),flush=True)
        arrays.update({split+'_'+k:np.concatenate(v) for k,v in chunks.items()})
    np.savez_compressed(out/'dataset.npz',**arrays)
    save(out/'dataset_summary.json',dict(attempted=len(reports),accepted=sum(r['success'] for r in reports),
        train_examples=len(arrays['train_y']),validation_examples=len(arrays['validation_y']),
        dataset_sha256=sha(out/'dataset.npz'),hold_sample_stride=25,
        limitation='success-conditioned demonstrations; every control step uses fresh frames, only saved hold samples are thinned'))


def evaluate(out,model_dir,split,mode,*,controller='learned',image_mode='normal',name=None):
    dest=out/model_dir/(name or f'{split}_{controller}_{image_mode}')
    if dest.exists():raise FileExistsError(dest)
    dest.mkdir(parents=True)
    predict=None
    if controller=='learned':_,predict,_=load_sphere_policy(out/model_dir/'best.pt','cuda')
    reports=[]
    for cfg in json.loads((out/'manifest.json').read_text())[split]:
        config={**cfg,'hold_mode':mode}
        report,_,_=episode(config,controller,policy=predict,output=dest/cfg['scene_id'],
                           vision=controller=='learned',image_mode=image_mode,retain_examples=False)
        reports.append(report);save(dest/'episodes.json',reports)
        print(json.dumps(dict(phase=dest.name,model=model_dir,mode=mode,scene=cfg['scene_id'],success=report['success'])),flush=True)
    summary=dict(successes=sum(r['success'] for r in reports),trials=len(reports),hold_mode=mode,
        controller=controller,image_mode=image_mode,checkpoint_sha256=sha(out/model_dir/'best.pt') if predict else None)
    save(dest/'summary.json',summary)
    return summary


def run(out,source):
    if (out/'manifest.json').exists() or (out/'pipeline.json').exists():
        raise FileExistsError('existing experiment: choose a new output directory; evidence must not be overwritten')
    out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1)
    state=dict(completed=[],running=None,failed=None)
    def stage(name,fn):
        state['running']=name;save(out/'pipeline.json',state)
        try:result=fn()
        except Exception as exc:
            state['failed']=repr(exc);save(out/'pipeline.json',state);raise
        state['completed'].append(name);state['running']=None;save(out/'pipeline.json',state)
        return result
    # Freeze executable source before data collection or any evaluation.
    hashes={}
    for folder in ('controllers','envs','models','training','data_generation','visualization','sensors','evaluation','scripts','tests'):
        for path in (ROOT/folder).rglob('*.py'):
            relative=path.relative_to(ROOT);target=out/'source'/relative
            target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(path,target)
            hashes[relative.as_posix()]=sha(path)
    save(out/'source_hashes.json',hashes)
    stage('collect',lambda:collect(out,source))
    args=SimpleNamespace(out=out,model_dir='model',device='cuda',epochs=100,
                         learning_rate=1e-4,init_checkpoint=out/'baseline/best.pt')
    stage('train',lambda:train(args,model_class=SphereRescuePolicy,loader=load_sphere_policy,
                              version=POLICY_VERSION,camera=SPHERE_CAMERA))
    torch.set_num_threads(1)
    baseline=stage('validation_baseline',lambda:evaluate(out,'baseline','validation','fixed'))
    visual=stage('validation_visual',lambda:evaluate(out,'model','validation','visual',name='validation_visual'))
    fixed=stage('validation_fixed',lambda:evaluate(out,'model','validation','fixed',name='validation_fixed'))
    mode='visual' if visual['successes']>=fixed['successes'] else 'fixed'
    save(out/'selection.json',dict(model_dir='model',hold_mode=mode,baseline=baseline,visual=visual,fixed=fixed,
        criterion='candidate mode selected by validation successes; visual wins ties; no test used'))
    save(out/'test_freeze.json',dict(model_sha256=sha(out/'model/best.pt'),baseline_sha256=sha(out/'baseline/best.pt'),
        manifest_sha256=sha(out/'manifest.json'),hold_mode=mode,source_hashes_sha256=sha(out/'source_hashes.json')))
    for controller,image_mode in (('learned','normal'),('learned','black'),('learned','repeat_latest'),('close_only','normal'),('expert','normal')):
        stage(f'test_{controller}_{image_mode}',lambda c=controller,m=image_mode:evaluate(out,'model','test',mode,controller=c,image_mode=m))
    stage('test_baseline',lambda:evaluate(out,'baseline','test','fixed'))
    alternative='fixed' if mode=='visual' else 'visual'
    stage('test_alternative_hold',lambda:evaluate(out,'model','test',alternative,name='test_alternative_hold'))
    from scripts.render_sphere_examples import render_examples
    from scripts.audit_sphere_experiment import audit
    stage('render',lambda:render_examples(out,'cuda'))
    stage('audit',lambda:audit(out))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--source',type=Path,required=True)
    args=parser.parse_args();run(args.out,args.source)
