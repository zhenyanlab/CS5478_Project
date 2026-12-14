from whole58 import *
root=Path('results');out=root/'whole58';test=root/'fresh56'
torch.set_num_threads(1);st.base=st.make_cylinder_sim()[0];pred=load256(out/'direct.pt')
for g,k in [(2,52),(17,50)]:
    p=test/'test'/str(g);folder=out/f'fresh56_{g}_{k}'
    rerun=folder/'rerun.npz'
    metrics,_=rollout(st.base,p,read(p/'cases.json')[k],pred,opening=10,record_path=rerun,sensor_cls=WholeHistory256)
    with np.load(rerun) as a,np.load(out/f'actions_normal/fresh_{g}_{k}.npz') as b:
        result=dict(metrics=metrics,same_contacts=np.array_equal(a['post'],b['post']),same_actions=np.array_equal(a['actions'],b['actions']))
    save(folder/'rerun.json',result);print(result)
