"""Reproduce V133 command/physical timing and one-input-at-a-time offline checks."""
from report133 import ROOT,OUT,np,csv,read,sha
from collections import Counter

def main():
    d=ROOT/'sequence133';raw=read(d/'results.json')
    assert raw['model']==sha(d/'catch.pt')
    ref=read(d/'audit/replay.json')
    assert ref['source']==sha(d/'results.json')
    cases=[];delay=[];counts=Counter()
    for r in ref['rows']:
        m=raw['rows'][r['index']]['model']
        cs=r['model']['close']
        first=cs[0] if cs else -1
        counts[first,m['stable']]+=1
        dt=None
        if m['active']:
            dt=m['ms']-cs[-1];assert dt>0
            if m['stable']:delay.append(dt)
        cases.append([r['index'],','.join(map(str,cs)),m['ms'] if m['active'] else None,dt,m['stable']])
    assert len(cases)==raw['summary']['eligible'] and len(delay)==raw['summary']['won']
    with (OUT/'events.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f);w.writerow('编号 全部开转合时刻ms 有效夹回ms 最后发令至夹回ms 稳接'.split());w.writerows(cases)
    data=np.loadtxt(OUT/'timing20_groups.csv',delimiter=',',skiprows=1)
    original=np.loadtxt(OUT/'timing20.csv',delimiter=',',skiprows=1)
    assert data.shape==(500,12) and np.isfinite(data).all()
    np.testing.assert_array_equal(original>=0,data[:,:7]>=0)
    with np.load(ROOT/'audit131/features.npz') as z:
        meta=z['meta'];u=z['expert']
    valid=np.isin(meta[:,0],read(ROOT/'forecast115/plan.json')['validation'])
    where=valid&(meta[:,1]==1)
    np.testing.assert_array_equal(data[:,0],meta[where,0])
    np.testing.assert_array_equal(data[:,1],u[where,6])
    with np.load(d/'features.npz') as z:
        np.testing.assert_array_equal(data[:,2]>=0,z['act'][where,6]>0)
    t=np.where((~valid)&(meta[:,3]==1))[0];ix=np.unique(meta[t,0],return_index=True)[1]
    first=t[ix];last=t[np.r_[ix[1:]-1,len(t)-1]]
    assert len(ix)==10000
    lines=['# 脱手后 20 毫秒合爪是怎么决定的','',
        '模型在脱手时刻、20 ms、40 ms 等时刻滚动决策。训练用专家当下发出的开合命令，采用二分类交叉熵，对开合切换时刻加权 1.4 倍。推理时开合得分大于等于 0 输出合，小于 0 输出开。这个分数没有校准成抓取成功概率。训练辅助头预测的 20 ms 后圆柱位置不直接触发合爪。','',
        f"训练集中 {sum(meta[first,1]==1)}/10000 条首次由开转合发生在 20 ms，{sum(np.diff(np.r_[ix,len(t)])>1)} 条有多次尝试。最后发出合爪指令到物理夹住的中位间隔为 {np.median(meta[last,2]):.0f} ms。专家依次试多套计划并保留第一个成功解，标签未证明合爪时刻唯一或最优。",'',
        '## 新随机闭环','',
        f"本轮 {len(cases)} 次计分中，{counts[20,True]+counts[20,False]} 次在 20 ms 首次由开转合，{counts[20,True]} 次最终稳接，包含后续再次尝试。所有稳接记录从最后一次合爪指令到首次有效双指夹持的中位间隔为 {np.median(delay):.0f} ms。",'',
        '| 首次开转合 | 次数 | 最终稳接 |','|---|---:|---:|']
    for j in sorted({i for i,_ in counts}):
        lines.append(f"| {str(j)+' ms' if j>=0 else '未发生'} | {counts[j,True]+counts[j,False]} | {counts[j,True]} |")
    normal=data[:,2]>=0;actual=data[:,1]>0
    lines+=['','## 500 条验证轨迹上的输入对照','',
        f"只看脱手后 20 ms 这一步，模型选择合爪 {normal.sum()} 次，专家选择合爪 {actual.sum()} 次，其中两者都合爪 {sum(normal&actual)} 次。模型合而专家开 {sum(normal&~actual)} 次，模型开而专家合 {sum(~normal&actual)} 次。",'',
        '每次只替换一组输入，用脱手时的 8 帧历史替换 20 ms 时的 8 帧历史。步号对照只从 1 改成 0。其余输入保持一致。','',
        '| 对照 | 合爪次数 | 相对正常输入改变决定的次数 |','|---|---:|---:|']
    for i,name in enumerate(['正常','步号','图像','全部机器人观测','全部输入回到脱手时','触觉、开度和手部运动等前 27 维','之前的平移旋转指令','之前的开合指令','关节位置与速度','夹爪位置与速度'],2):
        q=data[:,i]>=0
        lines.append(f'| {name} | {q.sum()} | {sum(q!=normal)} |')
    lines+=['','这是离线敏感性检查，替换输入会产生不同步的历史。各行不能相加，不能据此给某个信号分配因果权重，专家指令一致率也不等于闭环稳接率。','',
        '[实际事件表](events.csv) · [离线得分](timing20_groups.csv) · [对照脚本](../../scripts/clock133.py) · [开合输出](../../scripts/train123.py) · [专家控制](../../scripts/wrist114.py) · [专家筛选](../../scripts/generate109.py)']
    (OUT/'timing20.md').write_text('\n'.join(lines),encoding='utf8')
if __name__=='__main__':main()
