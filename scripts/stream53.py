"""Stream completed search groups into verified camera examples, with restart checkpoints."""
from expand_samples53 import process,Path,sys,json,mp,st
import time

def ready(data,i):
    p=data/'train'/str(i)/'cases.json'
    if not p.exists():return False
    try:
        rows=json.loads(p.read_text())
        top=sorted((r for r in rows if r['status']=='eligible'),key=lambda r:r['rank'])[:6]
        for r in top:
            f=data/'solutions'/f"{i}_{r['id']}.json"
            if not f.exists():return False
            s=json.loads(f.read_text())
            if not s['success'] and s['attempt']<120:return False
        return True
    except json.JSONDecodeError:return False

if __name__=='__main__':
    root=Path(sys.argv[1]);data=root/'heavy53';out=root/'expanded53'
    pending=set(json.loads((data/'plan.json').read_text())['ids'])
    running={};reports=[];deadline=time.monotonic()+5400
    with mp.Pool(6,st.init,(mp.Lock(),)) as pool:
        while pending or running:
            for i in sorted(pending.copy()):
                f=out/f'group_{i}.json'
                if f.exists():reports.extend(json.loads(f.read_text()))
                elif ready(data,i):
                    running[i]=pool.apply_async(process,((root,'heavy53','heavy53/solutions',str(i),True),))
                else:continue
                pending.remove(i)
            for i,task in list(running.items()):
                if not task.ready():continue
                rows=task.get();reports.extend(rows);del running[i]
                (out/f'group_{i}.json').write_text(json.dumps(rows))
                print(i,len(rows),sum(r['repair'] for r in rows),flush=True)
            if time.monotonic()>deadline:raise TimeoutError(sorted(pending))
            time.sleep(2)
    (out/'new.json').write_text(json.dumps(reports,indent=2))
