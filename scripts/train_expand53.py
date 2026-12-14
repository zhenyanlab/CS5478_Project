"""Repeat direct52 fitting with the expanded, audited training manifest."""
from direct52 import *
from audit_expand53 import audit

def train(root):
    audit(root);out=root/'expanded53'
    assert (root/'independent54/frozen.json').exists()
    if (out/'direct.pt').exists():raise FileExistsError(out/'direct.pt')
    manifest=read(out/'manifest.json');parts=[]
    for name in manifest['files']:
        with np.load(root/name) as z:parts.append(tuple(z[k] for k in ('images','proprio','y')))
    assert sum(len(v[2]) for v in parts)==manifest['stats']['windows']
    torch.manual_seed(53);torch.set_num_threads(1)
    train_arrays(root,out,parts,manifest['files'])

if __name__=='__main__':train(Path(sys.argv[1]))
