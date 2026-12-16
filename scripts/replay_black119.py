"""Independent physics verification of scored cases, without running inference again."""
from pathlib import Path
import sys, time
import diagnose112 as d
from independent114 import verify
from verify119 import sha, SHA


def replay(out):
    batch, = (out / 'eval').glob('*/plan.json')
    plan = d.read(batch)
    assert plan['model'] == SHA == sha(out.parent/'catch.pt') and plan['count'] == 512
    assert batch.parent.name == plan['run']
    audit = out/'audit'
    audit.mkdir(exist_ok=True)
    rows = []
    pending = []
    deadline = time.monotonic()+1200

    def wait_file(path):
        while not path.is_file():
            if time.monotonic()>deadline:
                raise TimeoutError(path)
            time.sleep(.3)
        return d.read(path)

    with d.mp.Pool(4,d.st.init,(d.mp.Lock(),)) as pool:
        for i in range(plan['count']):
            r = wait_file(batch.parent/f'{i}.json')
            assert r['index'] == i
            rows.append(r)
            if r['eligible']:
                pending.append(pool.apply_async(d.case, ((batch.parent,r),)))
            if (i+1)%64 == 0:
                for job in pending:
                    if job.ready():job.get()
                print('trials',i+1,'replayed',sum(job.ready() for job in pending),flush=True)
        result = [job.get() for job in pending]
    final = wait_file(out/'results.json')
    assert final['rows']==rows and final['run']==plan['run'] and final['model']==SHA
    assert [r['index'] for r in result]==[r['index'] for r in rows if r['eligible']]
    assert all(r['expert']['stable_contact'] for r in result)
    verify(out)
    d.write(audit/'replay.json',dict(source=sha(out/'results.json'),rows=result))
    print('verified',len(result),'plus',final['summary']['other_success'],flush=True)


if __name__=='__main__':replay(Path(sys.argv[1]))
