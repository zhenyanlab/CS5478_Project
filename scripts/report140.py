"""V140 report from verified simulation runs and exported supervision."""
from pathlib import Path
from collections import Counter
import csv,io,zipfile,hashlib
from verify140 import read,sha,verify_training
from report139 import ROOT,selection,fmt,totals,trials,difference,np,write_csv,retry_check,trajectories

OUT=Path('output/mt140')
DATA=ROOT/'recover140_data'
NAMES={'track139':'V139','repair140':'V140'}

def package():
    log=read(OUT/'audit-500.json')
    rows={r['id']:r for r in read(OUT/'attempts-500.json')}
    index=io.StringIO(newline='')
    w=csv.writer(index)
    w.writerow(['训练编号','脱手后模型控制步数','专家接手_ms','首次合格夹回_ms','专家追抓步数','稳接采样点','视频帧数','视频SHA256','脱手状态SHA256'])
    target=OUT/'corrections-139.zip'
    with zipfile.ZipFile(target.with_suffix('.part'),'w') as z:
        for r in log:
            if not r['ok']:continue
            i=r['id']
            assert rows[i]['model']==sha_ref and r['state']==rows[i]['state']
            j=r['begin']
            w.writerow([i,j,20*j,r['ms'],r['steps']-j,501,r['frames'],r['video'],r['state']])
            clip=DATA/'clips'/f'{i}.zip'
            assert sha(clip)==r['zip']
            with zipfile.ZipFile(clip) as source:
                assert source.testzip() is None and len(source.namelist())==3
                for name in source.namelist():z.writestr(name,source.read(name))
        z.writestr('index.csv',index.getvalue().encode('utf-8-sig'))
    with zipfile.ZipFile(target.with_suffix('.part')) as z:
        assert len(z.namelist())==418 and len(set(z.namelist()))==418 and z.testzip() is None
        for r in log:
            assert hashlib.sha256(z.read(f"fresh/{r['id']}.mp4")).hexdigest()==r['video']
    target.with_suffix('.part').replace(target)
    (OUT/'index.csv').write_bytes(index.getvalue().encode('utf-8-sig'))
    print('verified',target,target.stat().st_size,sha(target))

sha_ref=read(ROOT/'track139/fit.json')['weights']

def early(folder):
    data=read(folder/'results.json')
    all_close=short=short_close=early_contact=0
    touch=[]
    for row in data['rows']:
        if not row['eligible']:continue
        with np.load(folder/'eval'/data['run']/f"{row['index']}.npz") as z:
            jaw=z['model_actions'][:,6]
            post=z['model_post']
        close=int(len(jaw)>1 and jaw[0]<0 and jaw[1]>0)
        all_close+=close
        m=row['model']
        if m['caught'] and not m['active'] and m['free_ms']<20:
            short+=1
            short_close+=close
            early_contact+=int(m['ms']<=20)
            first=2*(1+int(np.flatnonzero(post[:,0]>0)[0]))
            touch.append(dict(model=folder.name,index=row['index'],first_jaw=float(jaw[0]),
                          first_robot_ms=first,bilateral_ms=m['ms'],free_ms=m['free_ms']))
    write_csv(OUT/(folder.name+'-short.csv'),touch)
    return all_close,short,short_close,early_contact

def main():
    info=verify_training(ROOT/'repair140')
    counts=Counter(r['reason'] for r in read(OUT/'attempts-500.json'))
    assert counts==dict(corrected=139,already_stable=210,no_ground=111,unsolved=37,no_time=3)
    scores,seeds=trials(NAMES,OUT)
    previous,new=scores
    groups={};late={}
    for (key,name),q in zip(NAMES.items(),scores,strict=True):
        folder=ROOT/key
        location=OUT if name=='V140' else OUT.parent/'mt139'
        groups[name]=trajectories(folder,read(location/'separation.json'))
        late[name]=retry_check(folder,location/'retry.json')
        assert len(selection(groups[name],'all'))==q['active']
        assert len(selection(groups[name],'stable'))==q['won']
    write_csv(OUT/'contact.csv',[dict(model=name,**r) for name,g in groups.items() for r in g])
    diff,lo,hi=difference(new['won'],new['eligible'],previous['won'],previous['eligible'])
    with (OUT/'timing.csv').open() as f:timing=list(csv.DictReader(f))
    ts={int(r['seed']) for r in timing}
    assert len(ts)==16 and not ts.intersection(seeds)
    elapsed=np.array([float(r['action_ms']) for r in timing])
    assert all(0<float(x['input_ms'])+float(x['gpu_ms'])<=float(x['action_ms'])+1e-6 for x in timing)
    lines=['# V140 模型追赶后由专家纠偏','',
        f"在专家有解的 {new['eligible']} 次随机撞脱中，V140 有效夹回 {new['active']} 次，稳住一秒 {new['won']} 次，稳接率 {new['rate']:.2%}。相比 V139 变化 {diff:+.2f} 个百分点，独立样本差值的 95% 区间为 {lo:+.2f} 至 {hi:+.2f} 个百分点。"+('区间包含零，还不能确认提升或退步。' if lo<=0<=hi else '还需要用新随机输入复核。'),'',
        '## 独立随机闭环','',
        '| 版本 | 专家有解 | 漏抓 | 首次接触无效 | 有效夹回 | 夹回后落地 | 失力未落地 | 稳接 | 稳接率 | 夹回后稳住比例 |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for name,q in zip(NAMES.values(),scores,strict=True):
        lines.append(f"| {name} | {q['eligible']} | {q['counts'].get('miss',0)} | {q['counts'].get('invalid',0)} | {q['active']} | {q['ground']} | {q['lost']-q['ground']} | {q['won']} | {q['rate']:.2%} | {q['won']/q['active']:.2%} |")
    lines+=['','V139 读取历史存档。V140 只使用选定权重，独立随机生成 256 次撞脱。每次撞击前机械臂移动中保持夹紧，80 克红球撞脱。确认同段完全脱离至少 20 毫秒且最大间隙至少 1 毫米，触地前主动夹回后，每 2 毫秒检查一遍双指受力与触地，连续 501 点通过才算稳接。专家未找到解的记录不计模型失败。','',
        '| 版本 | 全部撞脱 | 双指受力 | 有效夹回 | 稳接 | 夹回后落地 | 失力未落地 | 未评分 | 其中模型独立稳接 |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for (path,name),q in zip(NAMES.items(),scores,strict=True):
        lines.append('| '+name+' | '+' | '.join(map(str,(*totals(ROOT/path),q['unscored'],q['other_success'])))+' |')
    lines+=['','沿用首次双指受力的主判定。另重放首次接触无效后的已记录动作，检查第一次合格夹回后能否稳满一秒。重放不会生成新的策略决策，结果仅作诊断，不回写主分数。','']
    for name,(invalid,qualified,stable) in late.items():
        lines.append(f"- {name} 有 {invalid} 条首次接触无效，{qualified} 条后来合格夹回，{stable} 条稳满一秒。")
    lines+=['','## 首次接触为什么无效','',
        '| 版本 | 20 ms 时从开转合 | 首次接触无效 | 其中完全脱离不足 20 ms | 短脱离且 20 ms 转合 | 短脱离且 20 ms 内已双指受力 |',
        '|---|---:|---:|---:|---:|---:|']
    for key,name in NAMES.items():
        a,b,c,d=early(ROOT/key)
        lines.append(f'| {name} | {a} | {late[name][0]} | {b} | {c} | {d} |')
    with (OUT/'repair140-short.csv').open(encoding='utf-8-sig') as f:short=list(csv.DictReader(f))
    assert len(short)==23 and all(float(r['first_jaw'])<0 and int(r['first_robot_ms'])<=20 for r in short)
    assert np.median([int(r['first_robot_ms']) for r in short])==2
    lines+=['','两轮在 20 毫秒时从开转合的次数相同。[V140 的 23 次短脱离](repair140-short.csv)首条指令全部为张开，但圆柱与机器人任意部位再次接触的时间中位数仅为 2 毫秒。只有 3 次在 20 毫秒内已经双指受力。重新触碰与夹回是两个不同事件。','',
        '本轮专家最早在 20 毫秒接手，第一步没有新增纠偏标签。后续宜单独核查脱手识别时的短暂接触抖动、首步平移、转腕和实际指垫张开量，再决定如何训练。以上记录不能证明将合爪统一延后就能解决问题。','']
    lines+=['','## 计分记录的物理轨迹','',
        '以每条夹回前末次合爪发令和实际接触的时刻对照。数值为中位数，横向偏差是夹爪中心到圆柱轴线的垂直距离，角度偏差是闭合方向偏离轴线垂线的角度。各结果分项是在评测后统计的。','',
        '| 结果 | 版本 | 次数 | 发令时偏差 mm | 接触时偏差 mm | 接触夹角偏差 ° | 相对速度 m/s |',
        '|---|---|---:|---:|---:|---:|---:|']
    for kind,title in [('all','全部有效夹回'),('ground','夹回后落地'),('interrupted','失力未落地'),('stable','稳接')]:
        for name,records in groups.items():
            r=selection(records,kind)
            lines.append(f"| {title} | {name} | {len(r)} | "+' | '.join(fmt(r,k) for k in ('command_mm','contact_mm','contact_deg','velocity_mps'))+' |')
    lines+=['','## 139 条纠偏记录的来历','',
        '只从原训练分区抽取 500 条。V139 已稳接 210 条，另有 111 条发生接触且未触地但未通过稳接，本轮未拿它们生成纠偏标签。其余 179 条漏抓或触地，3 条来不及接手，37 条专家在本次搜索中未找到解，139 条成功纠偏。训练分区上的救回次数不等同于新模型的测试成绩。','',
        '139 条中，原先有效夹回后落地 112 条、漏抓 20 条、首次接触无效后落地 7 条。每条回到原脱手状态，重放模型前 1 至 4 步，专家按该时刻实际状态重新计算动作。同次撞脱只保留一条成功分支，不增加独立撞脱数量。全部通过视频逐帧无损解码和时间戳核对、控制表重放、动作复算及一秒稳抓检查。','',
        '共 9,442 帧归档视频。接手前 309 条模型指令仅保留在历史中，全部排除在模仿目标之外。监督覆盖接手后的 518 个追抓动作和每条夹回后 10 个保持动作，共 1,908 个决策窗口。夹回后的完整一秒都保存在视频与控制表中。','',
        '## 监督微调','',
        '从 V139 单份权重开始，用 139 条纠偏记录和 1,800 条不同编号的原专家记录联合微调。每轮对纠偏示范加权采样 4 次，仍按 139 条计数。保留接触位置、相对速度、夹角、提前转腕与位置跟踪损失，开合使用专家动作监督。未使用强化学习。','',
        f"原内部验证的 500 条全部独立保留。用这 500 条上的动作损失选中第 {info['best']} 轮。训练耗时 {info['seconds']:.1f} 秒，峰值显存分配 {info['gpu_MB']} MiB。",'',
        '| 轮次 | 纠偏训练动作损失 | 内部验证动作损失 | 验证运动损失 | 验证开合损失 |','|---|---:|---:|---:|---:|']
    for r in info['history']:
        v=r['validation']
        lines.append(f"| {r['epoch']} | {r['correction_fit']['action']:.5f} | {v['action']:.5f} | {v['motion']:.5f} | {v['timing']:.5f} |")
    lines+=['','## 推理','',
        '独立进程加载一份 catch.pt，输入连续 8 帧间隔 20 毫秒的 1024×1024 图像、同步 8×54 维机器人观测和步号。输出平移、转动、开合共 7 个通道。正式评测中专家只用于判定任务是否有解，不接管模型。首次接触后模型继续控制 10 步，随后按原位置控制器保持。','',
        f"另抽 16 次撞脱测时。RTX 5070 上预传图像，共 {len(elapsed)} 次取图到发令，中位数 {np.median(elapsed):.2f} 毫秒，P95 为 {np.percentile(elapsed,95):.2f} 毫秒，超过 20 毫秒 {int((elapsed>20).sum())} 次。闭环仿真时钟在推理时暂停，未测实机。",'',
        f"权重 SHA-256 为 `{info['weights']}`。",'',
        '[单一权重](../../results/heavy61_delivery/repair140/catch.pt) · [纠偏视频与两张表](corrections-139.zip) · [索引](index.csv) · [逐条测试](trials.csv) · [逐条偏差](contact.csv) · [记录与复查](run.md) · [回归结果](tests.log)','']
    (OUT/'results.md').write_text('\n'.join(lines),encoding='utf8')
    print('verified',info['weights'],new['won'],new['eligible'])
if __name__=='__main__':
    import sys
    if '--pack' in sys.argv:package()
    else:main()
