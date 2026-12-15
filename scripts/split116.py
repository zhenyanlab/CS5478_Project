"""Repack by complete 25-episode shards. Each archive can be used on its own."""
from pathlib import Path
import sys,zipfile,hashlib,shutil,json,csv,io
from merge109 import table,encode
from pack_position_data import read,digest,write
LIMIT=10**9
def split(out):
    src=out/read(out/'package.json')['archive']
    dest=out/'parts-1GB'
    dest.mkdir(exist_ok=True)
    assert shutil.disk_usage(dest).free>10*10**9
    assert digest(src)==read(out/'package.json')['sha256']
    with zipfile.ZipFile(src) as z:
        def get(k):return table(z.read(k+'.csv'))
        header,*rows=get('index');fh,*ft=get('features')
        audit=get('audited');corr=get('correction')
        assert len(rows)==len(ft)==10500
        original={v[66:]:v[:64] for v in z.read('SHA256SUMS.txt').decode().splitlines()}
        covered=set();seen=set();summary=[]
        for i in range(8):
            start=(420*i//8)*25;end=(420*(i+1)//8)*25
            stem=f'CS5478-115-{i+1:02d}-of-08'
            final=dest/(stem+'.zip');tmp=dest/(stem+'.part')
            records=rows[start:end];features=ft[start:end]
            ids={r[0] for r in records}
            assert not ids.intersection(seen) and len(ids)==len(records) and [r[0] for r in records]==[a[0] for a in features]
            seen.update(ids)
            files=[k for r in records for k in r[20:23]]+sorted(set(a[2] for a in features))
            assert not covered.intersection(files)
            covered.update(files)
            tr=sum(r[25]=='训练' for r in records);val=len(records)-tr
            hashes=[]
            with zipfile.ZipFile(tmp,'w') as part:
                def add(k,data):
                    sha=hashlib.sha256(data).hexdigest()
                    if k in fileset:assert original[k]==sha
                    hashes.append(sha+'  '+k);part.writestr(k,data)
                fileset=set(files)
                for name in files:add(name,z.read(name))
                add('index.csv',encode([header,*records]))
                add('features.csv',encode([fh,*features]))
                for name,entries in [('audited',audit),('correction',corr)]:
                    add(name+'.csv',encode([entries[0]]+[r for r in entries[1:] if r[0] in ids]))
                note=z.read('README.txt').decode('utf-8-sig')
                note=note.replace('10,000 条训练示范',f'{tr} 条训练示范').replace('500 条独立的内部验证示范',f'{val} 条独立的内部验证示范').replace('420 个按原始批次',f'{len(files)-len(records)*3} 个按原始批次')
                add('README.txt',(f'独立数据包 {i+1}/8，共 {len(records)} 条。可单独解压使用。请分别解压至不同文件夹，各包内的索引仅对应本包。\n\n'+note).encode('utf-8-sig'))
                part.writestr('SHA256SUMS.txt','\n'.join(hashes)+'\n')
            assert tmp.stat().st_size<=LIMIT
            with zipfile.ZipFile(tmp) as test:
                assert len(test.namelist())==len(set(test.namelist()))==len(hashes)+1
                assert test.read('SHA256SUMS.txt').decode().splitlines()==hashes
                for line in hashes:assert hashlib.sha256(test.read(line[66:])).hexdigest()==line[:64]
                assert table(test.read('index.csv'))[1:]==records and table(test.read('features.csv'))[1:]==features
                assert len(table(test.read('audited.csv')))-1==len(records)//25
                for row,feat in zip(records,features):
                    for name in [*row[20:23],feat[2]]:assert test.getinfo(name).file_size>0
            tmp.replace(final)
            summary.append([final.name,tr,val,final.stat().st_size,digest(final)])
            print(*summary[-1],flush=True)
        assert seen=={r[0] for r in rows} and covered=={k for k in original if k.startswith(('train/','validation/','features/'))}
        assert sum(r[1] for r in summary)==10000 and sum(r[2] for r in summary)==500
        (dest/'parts.csv').write_bytes(encode([['文件名','训练条数','验证条数','字节','SHA256'],*summary]))
        (dest/'SHA256SUMS.txt').write_text(''.join(r[4]+'  '+r[0]+'\n' for r in summary),encoding='ascii')
        print('complete',len(seen),len(covered),max(r[3] for r in summary))
if __name__=='__main__':split(Path(sys.argv[1]))
