"""Cross-check paired results, the input example, weights and per-group counts."""
from whole58 import *
import hashlib

def audit(root):
    out=root/'whole58'
    old=read(root/'whole57/training.json');new=read(out/'training.json')
    assert old['keys']==new['keys'] and old['windows']==new['windows']==3083
    assert len(new['curve'])==45 and np.isfinite(new['curve']).all()
    ck=out/'direct.pt';pred=load256(ck)
    with np.load(out/'window_17_3.npz') as z,np.load(root/'whole57/input_17_3/window.npz') as ref:
        assert z['images'].shape==(8,256,256,3)
        np.testing.assert_array_equal(z['proprio'],ref['proprio'])
        np.testing.assert_array_equal(z['times'],ref['times'])
        action=pred(z)
    with np.load(out/'actions_normal/fresh_17_3.npz') as z:
        np.testing.assert_allclose(action,z['actions'][0,[0,1,2,6]],atol=1e-5,rtol=0)
    counts={}
    for dataset in ('fresh56','fresh58'):
        counts[dataset]={}
        for g in read(root/dataset/'plan.json')['ids']:
            a,b=[read(root/f'whole{v}'/f'normal_{g}.json') for v in (57,58)] if dataset=='fresh56' else [read(root/dataset/f'{s}_{g}.json') for s in (128,256)]
            counts[dataset][g]=paired(a,b)
    changed=0
    for c in read(root/'fresh56/frozen.json'):
        name=f"fresh_{c['group']}_{c['id']}.npz"
        with np.load(out/'actions_normal'/name) as a,np.load(out/'actions_black'/name) as b:
            changed+=int(not np.allclose(a['actions'][0],b['actions'][0]))
    result=dict(sha256=hashlib.sha256(ck.read_bytes()).hexdigest(),parameters=[old['parameters'],new['parameters']],
                training_mae=[old['mae'],new['mae']],first_action_changed=changed,groups=counts,
                reused=read(out/'summary.json'),fresh=read(root/'fresh58/summary.json'))
    save(out/'audit.json',result);print(result)
if __name__=='__main__':
    torch.set_num_threads(1);audit(Path(sys.argv[1]))
