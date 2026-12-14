"""Export the actual first decision window and check it against the recorded action."""
from whole57 import *
from envs.observations.observable_obs import OBS_NAMES
from PIL import Image
import csv
root=Path(sys.argv[1]);out=root/'whole57';p=root/'fresh56/test/17'
dest=out/'input_17_3';dest.mkdir(exist_ok=True)
st.base=st.make_cylinder_sim()[0];pred=load(out/'direct.pt');first=[]
def capture(f):
    if not first:first.append(f)
    return pred(f)
rollout(st.base,p,read(p/'cases.json')[3],capture,opening=10,sensor_cls=WholeHistory)
f=first[0];np.savez_compressed(dest/'window.npz',**f)
with np.load(out/'actions_normal/fresh_17_3.npz') as z:
    np.testing.assert_allclose(pred(f),z['actions'][0,[0,1,2,6]],rtol=0,atol=1e-5)
names=list(OBS_NAMES)+['prev_'+k for k in ('vx','vy','vz','wx','wy','wz','grip')]+[f'q{i+1}' for i in range(7)]+[f'dq{i+1}' for i in range(7)]
assert len(names)==48 and f['proprio'].shape==(8,48)
with (dest/'state.csv').open('w',newline='') as stream:
    w=csv.writer(stream);w.writerow(['relative_ms',*names])
    for j,h in enumerate(f['proprio']):w.writerow([(j-7)*20,*h])
np.testing.assert_array_equal(f['images'][-1],np.asarray(Image.open(out/'frames/17_3.png')))
Image.fromarray(np.concatenate(f['images'],axis=1)).save(dest/'history.png')
