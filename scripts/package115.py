"""One portable Zip64 dataset, preserving the original bytes and independent validation split."""
from pathlib import Path
import zipfile,sys,hashlib,shutil
from merge109 import table,encode,check
from pack_position_data import read,digest,write
def require(ok):
    if not ok:raise ValueError('dataset integrity check failed')
def package(out):
    final=out/'CS5478-115-train10000-val500.zip'
    stage=final.with_suffix('.partial')
    plan=read(out/'plan.json')
    require(not plan['pilot'] and digest(out/'index.csv')==plan['index'] and digest(out/'shards.csv')==plan['shards'])
    header,*rows=table((out/'index.csv').read_bytes())
    parts=table((out/'shards.csv').read_bytes())[1:]
    require(len(rows)==10500 and len(parts)==420 and not final.exists() and shutil.disk_usage(out).free>12*1024**3)
    hashes=[];idx=[[ *header,'用途','来源轮次','实际完全脱离最大间隙_mm','接触后修正步数','随机抽查','逐帧表SHA256','控制表SHA256']]
    note="""CS5478 机械臂空中重抓数据集 · 115 轮

train 目录包含 10,000 条训练示范。validation 目录包含 500 条独立的内部验证示范。请按目录使用，避免把验证数据加入训练。模型正式测试使用另外生成的随机撞击，不在此包中。
每条以编号命名，mp4 为 256×256 全臂无损视频，-frames.csv 为逐帧表，-commands.csv 为控制表。为方便查找，文件按编号前六位放在子目录中。index.csv 含包内相对路径和 SHA256。audited.csv 列出每 25 条随机抽取的 1 条记录。correction.csv 记录新增数据的抽查对照，未加入失败演示。
运动中的夹爪夹持圆柱，80 克球撞击后发生完全脱手，并在触地前主动夹回。夹回后每 2 毫秒检查一次，共 501 个点，覆盖完整一秒。以脱手时刻为 0 毫秒。使用表内时间和成帧指令编号对齐，不能按行号对齐。夹住、撞击事件帧可能位于常规 20 毫秒控制周期中间。
commands.csv 的动作依次为三维平移、三维旋转和夹爪，数值为归一化指令。夹爪 +1 表示闭合，-1 表示张开。保留全部失败尝试直至成功。视频与两份控制相关表均为原始字节。
此包是视频和同步控制数据的交付包。训练使用的额外 54 维机器人观测和未来监督张量另见 features 目录。张量和索引的映射见 features.csv。SHA256SUMS.txt 覆盖除其自身以外的所有文件。请使用支持 ZIP64 的解压软件。
"""
    def put(z,name,blob):
        z.writestr(name,blob)
        h=hashlib.sha256(blob).hexdigest()
        hashes.append((name,h));return h
    mapping=[['轨迹编号','用途','特征文件','轨迹序号_从0起','观测起始行','动作起始行','追抓步数','接触后步数']]
    with zipfile.ZipFile(stage,'w',allowZip64=True) as z:
        import numpy as np
        for j,(k,path,sha,featsha,chosen) in enumerate(parts):
            source=out.parent/path
            require(digest(source)==sha)
            batch=rows[j*25:j*25+25]
            feature=out/('prepared' if plan['batches'][j][1]=='local' else 'remote')/(k+'.npz')
            require(digest(feature)==featsha)
            featname='features/'+k+'.npz'
            put(z,featname,feature.read_bytes())
            obs=act=0
            with zipfile.ZipFile(source) as src,np.load(feature) as data:
                ids=data['audit'][:,0]
                for a,r in enumerate(batch):
                    require(r[25]==path and r[0]==ids[a] and (r[30]=='1')==(r[0]==chosen))
                    group='train' if r[26]=='训练' else 'validation'
                    dest=[group+'/'+r[0][:6]+'/'+Path(p).name for p in r[20:23]]
                    sums=[put(z,name,src.read(old)) for name,old in zip(dest,r[20:23])]
                    require(sums[0]==r[24])
                    idx.append([*r[:20],*dest,*r[23:25],*r[26:],*sums[1:]])
                    mapping.append([r[0],r[26],featname,a,obs,act,r[8],10])
                    act+=int(r[8])+10;obs+=int(r[8])+17
                require(act==len(data['u'])==len(data['y']) and obs==len(data['obs'])==len(data['rgb']))
            if (j+1)%80==0:print('packed',25*(j+1),flush=True)
        corr=table((out/'correction-115001-160.csv').read_bytes())+table((out/'correction-119001-240.csv').read_bytes())[1:]
        require(len(corr)==401)
        put(z,'index.csv',encode(idx))
        put(z,'features.csv',encode(mapping))
        put(z,'audited.csv',encode([idx[0]]+[r for r in idx[1:] if r[29]=='1']))
        put(z,'correction.csv',encode(corr))
        put(z,'README.txt',(note+"""
features 目录含 420 个按原始批次保存的 NPZ 文件。批内可能同时有训练与验证轨迹，务必按 features.csv 中的用途拆分，避免泄漏。每条有 n 个追抓动作及 10 个夹回后动作，观测比动作多 7 行。第 j 个动作只用从观测起始行加 j 开始的连续 8 行。每条步号从零开始。
obs 为同步 54 维观测，u 为七通道控制，rgb 为 4×4 像素求和的训练缓存，除以 4080 即为模型首层平均池化后的值。原始画面请使用 MP4。y 只作训练监督，不得输入推理。y 的前 9 个数依次为 20、40、60 毫秒后圆柱相对当前手的三维位置，接着 9 个为三个时刻的圆柱轴方向，然后依次为当前相对速度、轴方向、角速度各 3 个数和 1 个偏斜量。audit、sha、video、source 用于复核。
""").encode('utf-8-sig'))
        z.writestr('SHA256SUMS.txt',''.join(h+'  '+name+'\n' for name,h in hashes))
    with zipfile.ZipFile(stage) as z:
        names=z.namelist()
        require(len(set(names))==len(names)==len(hashes)+1)
        require(z.read('SHA256SUMS.txt').decode().splitlines()==[h+'  '+name for name,h in hashes])
        require(len(table(z.read('audited.csv')))==421)
        saved=table(z.read('index.csv'))[1:]
        require(len(saved)==10500 and len(table(z.read('features.csv')))==10501)
        require({int(r[0]) for r in saved if r[25]=='验证'}==set(plan['validation']))
        require(sum(n.startswith('train/') for n in names)==30000 and sum(n.startswith('validation/') for n in names)==1500)
        for name,h in hashes:require(hashlib.sha256(z.read(name)).hexdigest()==h)
        for r in saved:
            check(*[z.read(n) for n in r[20:23]],r[:25])
    sha=digest(stage)
    stage.replace(final)
    final.with_suffix('.sha256').write_text(sha+'  '+final.name+'\n',encoding='ascii')
    write(out/'package.json',dict(archive=final.name,sha256=sha,bytes=final.stat().st_size,files=len(names),samples=len(saved)))
    print('verified',final.stat().st_size,len(names),sha,flush=True)
if __name__=='__main__':package(Path(sys.argv[1]))
