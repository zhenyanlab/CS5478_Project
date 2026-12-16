"""Read-only aggregation of archived contact traces and offline intervention results."""
from pathlib import Path
import csv,json,hashlib
import numpy as np
from collections import Counter

def read(path):
    return json.loads(path.read_bytes())

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def classify(c):
    if c.shape!=(501,4) or not c[0,3] or c[0,1]:
        raise ValueError('Need 501 samples starting at airborne bilateral contact')
    gap=c[:,3]==0
    transitions=np.diff(np.r_[0,gap,0].astype(int))
    duration=np.flatnonzero(transitions<0)-np.flatnonzero(transitions>0)
    return ('触地' if c[:,1].any() else '短暂失力未触地' if gap.any() else '稳接',
            int(max(duration,default=0))*2, bool(c[-51:,3].all()))

def load_traces(folder,seen):
    data=read(folder/'results.json')
    replay=read(folder/'audit/replay.json')
    assert replay['source']==sha(folder/'results.json') and data['model']==sha(folder/'catch.pt')
    assert [r['index'] for r in replay['rows']]==[r['index'] for r in data['rows'] if r['eligible']]
    records=[]
    for r in replay['rows']:
        i=r['index'];item=data['rows'][i];m=item['model'];a=r['model']
        assert item['index']==i and item['state_sha'] not in seen
        seen.add(item['state_sha'])
        if not m['active']:continue
        with np.load(folder/'eval'/data['run']/f'{i}.npz') as z:
            label,ms,last=classify(z['model_hold'])
            assert (label=='稳接')==m['stable'] and (label=='触地')==m['ground']
        f=a['contact'][-1];p=a['contact'][-2]
        assert f['ms']==m['ms']==p['ms']+20
        records.append(dict(index=i,kind=label,radial=f['radial_mm'],angle=f['angle'],speed=f['speed'],
                pre_mm=p['radial_mm'],pre_deg=p['angle'],gap_ms=ms,last100=last))
    return records

def subset(rows,label):
    return [r for r in rows if r['kind']==label]

def med(rows,key):
    return float(np.median([r[key] for r in rows]))

def main():
    base=Path('results/heavy61_delivery');out=Path('output/native16-contact')
    audit=read(out/'audit.json');d=base/'native16'
    assert audit['source']==sha(d/'results.json') and audit['model']==sha(d/'catch.pt')
    labels=['稳接','触地','短暂失力未触地']
    seen=set()
    main_rows=load_traces(d,seen)
    previous={name:load_traces(base/name,seen) for name in ('control120','depth120','wide121','vision122')}
    old=sum(previous.values(),[])
    assert len(main_rows)==84 and len(old)==272
    checks={r['index']:r for r in audit['rows']}
    ref=read(d/'audit/replay.json')['rows']
    assert len(checks)==len(ref)==121 and all(checks[r['index']]['category']==r['category'] for r in ref)
    assert all(x['trial']['TRG']=='stable' for x in checks.values())
    for r in main_rows:
        x=checks[r['index']];v=x['check'];r.update(pre_spin=v['pre_spin'],weak_N=min(v['forces']),
            pre_control=v['before_control'],opened_first=v.get('opened_before',False),**x['trial'])
    groups=[subset(main_rows,k) for k in labels]
    assert list(map(len,groups))==[34,33,17] and all(x['last100'] for x in groups[2])
    assert all(not x['opened_first'] for x in main_rows)
    a,b=med(main_rows,'radial'),med(main_rows,'angle')
    lines=['# 16 层 1024 模型的夹回与失稳诊断','',
           '256 次随机撞脱中，专家能稳接 121 次。按原规则计分，模型稳接 34 次（28.10%）。下表只分析其中 84 次合格主动夹回。其余 16 次没有夹到，21 次有接触但未满足主动夹回条件。','',
           '## 初次双指受力时的中位数','',
           '| 结果 | 次数 | 横向偏差 mm | 角度偏差 ° | 相对速度 m/s | 较弱侧法向力 N | 提前 20 ms 的偏差 mm | 提前 20 ms 的角度 ° |',
           '|---|---:|---:|---:|---:|---:|---:|---:|']
    for k,g in zip(labels,groups):
        lines.append(f'| {k} | {len(g)} | '+' | '.join(f'{med(g,f):.2f}' for f in ('radial','angle','speed','weak_N','pre_mm','pre_deg'))+' |')
    lines+=['','横向偏差是夹爪中心到圆柱轴线的最短距离。角度偏差指两指闭合方向偏离与圆柱轴线垂直的角度。相对速度按圆柱中心和夹爪中心的速度差计算。较弱侧法向力取两指各自接触法向力之和中较小的一个。接触时的力受冲击影响，不能据此判断电机夹力不足。','',
        f"33 次触地中有 {sum(x['radial']>a for x in groups[1])} 次横向偏差高于本批中位数 {a:.2f} mm。17 次未触地的失稳记录中，有 {sum(x['angle']>b for x in groups[2])} 次角度偏差高于本批中位数 {b:.2f}°。这两个中位数仅用于回顾分析。",'',
        f"未触地的 17 次都在最后 100 ms 恢复持续双指受力。每条最长连续中断时间为 {min(x['gap_ms'] for x in groups[2])} 至 {max(x['gap_ms'] for x in groups[2])} ms。仍按一秒内 501 个采样点全部达标的标准计为失败。",'',
        '## 物理重放','',
        '按脱手后的同一控制时刻，分别用专家的平移 T、旋转 R、开合 G 指令替换原动作。短轨迹用各自后续保持指令补到两者较长的追抓时长。首次双指接触所在的 20 ms 指令执行完后，统一用原位置保持控制器。每 2 ms 检查一次。未改写物体状态，未重新调用策略，未产生新测试分数。','',
        '| 原结果 | 原追抓指令 | 仅 T | 仅 R | 仅 G | T+R | T+G | R+G | 专家全部 |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for k,g in zip(labels,groups):
        lines.append(f'| {k} {len(g)} 次 | '+' | '.join(str(sum(x[m]=='stable' for x in g)) for m in ('none','T','R','G','TR','TG','RG','TRG'))+' |')
    lines+=['','表内是各项重放能稳接的次数，同一条可能被多项救回。原追抓指令加统一保持只能保留原有 34 次中的 33 次。单项替换也会破坏原来的成功。平移同时影响位置和速度，旋转会移动指尖，开合会改变接触时刻。这些试验不能把物理原因拆成互斥百分比。','',
        '50 次失稳里，首次失力前没有一次收到重新开爪指令。12 次在下一个控制时刻到来前或正好到达时已失稳。单独在夹回后保持闭爪，救回 0 次。没有单独改变夹紧力矩，不能排除力和摩擦的影响。','',
        '## 其他四组独立历史记录','',
        '只读复核共 272 次主动夹回。下表各格依次为次数、偏差中位数（mm）、角度中位数（°）。','',
        '| 组别 | 稳接 | 触地 | 失力未触地 |','|---|---:|---:|---:|']
    for k,g in [*previous.items(),('合计',old)]:
        lines.append(f'| {k} | '+' | '.join(f"{len(z)} / {med(z,'radial'):.2f} / {med(z,'angle'):.2f}" for z in [subset(g,c) for c in labels])+' |')
    lines+=['','[84 条明细](contacts.csv) · [121 条重放结果](audit.json) · [重放脚本](../../scripts/diagnose_native16.py) · [统计脚本](../../scripts/report_contact16.py)','',
        '复核命令','', '```powershell',r'.\.venv\Scripts\python.exe scripts/diagnose_native16.py',r'.\.venv\Scripts\python.exe scripts/report_contact16.py',r'.\.venv\Scripts\python.exe -m pytest tests/test_contact16.py -q','```']
    with (out/'contacts.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f)
        w.writerow('编号 结果 横向毫米 角度偏差度 相对速度米每秒 提前20ms横向毫米 提前20ms角度偏差度 最长连续失力毫秒 最后100ms双指受力 提前20ms相对倾转速度弧度每秒 较弱侧法向力牛顿 下次控制前失力 失力前重开 原追抓 平移 旋转 开合 平移旋转 平移开合 旋转开合 全替换'.split())
        for r in main_rows:w.writerow(r.values())
    (out/'diagnosis.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    print('Verified',len(seen),'eligible episodes and',len(main_rows)+len(old),'active grasps')
if __name__=='__main__':main()
