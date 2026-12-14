"""Render a recorded 256 decision sequence and verify its saved actions against the network."""
from whole58 import *
import export_intercept as replay
from unittest.mock import patch

def export(root,dataset,g,k):
    out=root/'whole58';src=root/dataset
    folder=out/'actions_normal' if dataset=='fresh56' else src/'actions_256'
    key=f'{g}_{k}';dest=out/(dataset+'_'+key);dest.mkdir(exist_ok=True)
    path=dest/(key+'.npz')
    with np.load(folder/('fresh_'+key+'.npz')) as z:
        np.savez_compressed(path,actions=z['actions'],post=z['post'],opening=z['opening'])
        expected=z['actions'][:,[0,1,2,6]];landed=bool(z['post'][:,1].any())
    video=dest/'video'
    if not (video/'solver.json').exists():
        with patch.object(replay,'CylinderFusionHistory',WholeHistory256):
            replay.export(src,path,video,allow_ground=landed,split='test')
    pred=load256(out/'direct.pt')
    with np.load(video/('failure.npz' if landed else 'expert.npz')) as z:
        np.testing.assert_array_equal(z['y'],expected)
        inputs=z['images'];state=z['proprio']
        actual=np.stack([pred(dict(images=x,proprio=h)) for x,h in zip(inputs,state)])
    delta=float(np.abs(actual-expected).max())
    cfg=read(video/'solver.json');cfg['selector']=dict(mode='whole256',steps=len(actual),max_abs=delta,pass_1e_5=delta<=1e-5)
    save(video/'solver.json',cfg);print(cfg)
if __name__=='__main__':
    torch.set_num_threads(1);export(Path(sys.argv[1]),*sys.argv[2:5])
