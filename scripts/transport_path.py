"""Replayable transport paths. Legacy trials retain their original target function."""
import numpy as np
from impact_retry import carry_target

def path_for(f):
    phase,omega=float(f['phase']),float(f['omega'])
    if 'origin' not in f:return -190,lambda j:carry_target(.02*j,phase,omega)
    origin=f['origin'].copy();first=int(f['first']);tilt=float(f['tilt'])
    if 'radii' in f:
        center=np.asarray(f['center']);radii=np.asarray(f['radii'])
        yaw=float(f['yaw']);ratio=float(f['vertical_ratio'])
        rotation=np.array([[np.cos(yaw),-np.sin(yaw)],[np.sin(yaw),np.cos(yaw)]])
        def random_target(j):
            a=omega*.02*j+phase
            offset=radii*np.array([np.cos(a),np.sin(a),np.sin(ratio*a+tilt)])
            offset[:2]=rotation@offset[:2]
            w=np.clip((j-first)/180,0.,1.)
            return origin+(center+offset-origin)*(w*w*(3-2*w))
        return first,random_target
    def target(j):
        xyz=carry_target(.02*j,phase,omega,True,tilt)
        w=np.clip((j-first)/180,0.,1.)
        return origin+(xyz-origin)*(w*w*(3-2*w))
    return first,target
