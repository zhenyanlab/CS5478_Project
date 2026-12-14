from continuous_retry import *
p=Path(sys.argv[1])
z=dict(np.load(p/'trace.npz'));events=json.loads((p/'events.json').read_text())
sim,_=make_cylinder_sim();d=sim.data;sim.fsm.r_des=grasp_orientation()
for i,a in enumerate(z['action']):
    if z['stage'][i]=='Align':
        if z['stage'][i-1]!='Align':
            axis=d.xmat[sim.ids.object_body].reshape(3,3)[:,2]
            angle=0 if abs(axis[2])>.7 else (np.arctan2(axis[1],axis[0]) % np.pi)-np.pi/2
            angles=iter(np.linspace(0,angle,55))
        t=next(angles);c,s=np.cos(t),np.sin(t)
        sim.fsm.r_des=np.array([[c,-s,0],[s,c,0],[0,0,1]])@grasp_orientation()
    d.xfrc_applied[sim.ids.object_body,:3]=next((e['force'] for e in events if e['frame']<=i<e['frame']+e['duration']),0.)
    step_legal(sim,a)
    np.testing.assert_allclose(d.qpos,z['q'][i],rtol=0,atol=1e-8)
    np.testing.assert_allclose(d.xpos[sim.ids.object_body],z['obj'][i],rtol=0,atol=1e-8)
print('Verified',len(z['q']),'action transitions')
