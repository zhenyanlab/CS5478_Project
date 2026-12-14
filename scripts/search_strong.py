from brake_intercept import solve
from moving_dataset import *
if __name__=='__main__':
    root=Path(sys.argv[1]);out=root/'search';out.mkdir()
    keys=json.loads((root/'paired.json').read_text())['selected']
    with mp.Pool(6,st.init,(mp.Lock(),)) as pool:
        for r in pool.imap_unordered(solve,[(root,out,k,10,180) for k in keys]):print(r,flush=True)
