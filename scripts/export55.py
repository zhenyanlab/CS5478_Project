from export_intercept import export
from direct52 import Path,sys,np,read,save,load_direct

def pair(root,key):
    run=root/'policy55';out=run/('pair_'+key)
    with np.load(run/'samples'/('heavy53_'+key+'_fix.npz')) as z:
        assert int(z['skip'])==2
        for side,prefix in [('failed','failed_'),('corrected','')]:
            path=out/(side+'_source')/(key+'.npz')
            path.parent.mkdir(parents=True,exist_ok=True)
            np.savez(path,actions=z[prefix+'actions'],post=z[prefix+'post'],opening=10)
            if not (out/side/'solver.json').exists():
                export(root/'heavy53',path,out/side,allow_ground=bool(prefix))
    pred=load_direct(root/'direct52/direct.pt')
    left=out/'failed'
    with np.load(left/'failure.npz') as z,np.load(run/'original'/('heavy53_'+key+'.npz')) as log:
        np.testing.assert_array_equal(z['y'],log['actions'][:,[0,1,2,6]])
        replay=np.stack([pred(dict(images=x,proprio=h)) for x,h in zip(z['images'],z['proprio'])])
        diff=float(np.max(np.abs(replay-z['y'])))
        np.testing.assert_array_equal(replay[:,3],z['y'][:,3])
        count=len(z['y'])
    cfg=read(left/'solver.json');cfg['selector']=dict(mode='logged_direct',logged_actions=count)
    save(left/'solver.json',cfg)
    save(out/'takeover.json',dict(model='direct52',shared_ticks=2,exact_logged_actions=count,
        reinference_max_abs=diff,reinference_pass_1e_5=diff<=1e-5))
if __name__=='__main__':pair(Path(sys.argv[1]),sys.argv[2])
