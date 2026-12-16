"""Render paired replay diagnostics. No new model trials or changes to the score."""
import csv,json
from pathlib import Path
import numpy as np
from hold137 import ROOT,OUT,MODES,digest
TITLES=['原始指令','持续夹紧','保持手部位置','保持位置并夹紧']

def timeline(ids,signals):
    import matplotlib as mpl
    mpl.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    mpl.rcParams.update({'font.family':'Microsoft YaHei','axes.unicode_minus':False,'font.size':11})
    fig=plt.figure(figsize=(11,5.3),facecolor='white')
    fig.text(.04,.905,'夹回后的一秒内，圆柱发生了什么？',fontsize=18,color='#142e43',weight='bold')
    colors=['#0b877b','#edac34','#bf504e','#523566']
    labels=['双指受力达标','仍有接触，双指受力未达标','离开机器人','已触地']
    fig.legend([Patch(facecolor=c) for c in colors],labels,loc='upper left',bbox_to_anchor=(.03,.86),
               ncol=4,frameon=False,handlelength=1.2,columnspacing=1.6)
    rows=[(11,0),(238,0),(238,2),(50,0),(50,1)]
    for x,w,lo,hi in [(.225,.405,0,100),(.65,.32,100,1000)]:
        ax=fig.add_axes([x,.20,w,.53])
        for i,(ident,mode) in enumerate(rows):
            a=signals[list(ids).index(ident),mode]
            codes=np.select([a[:,1].cumsum()>0,a[:,3]>0,a[:,0]>0],[3,0,1],default=2)
            bounds=np.r_[0,np.flatnonzero(np.diff(codes))+1,501]
            for j,k in zip(bounds,bounds[1:]):
                ax.broken_barh([(j*2,2*(k-j))],(i-.24,.48),facecolors=colors[codes[j]],linewidth=0)
        ax.set_xlim(lo,hi);ax.set_ylim(4.55,-.55)
        ax.set_xticks([0,20,40,60,80,100] if not lo else [200,400,600,800,1000])
        ax.set_yticks(range(5),[f'#{ident}   {TITLES[mode]}' for ident,mode in rows] if not lo else ['']*5)
        ax.tick_params(length=0,pad=8,colors='#283f56')
        ax.set_axisbelow(True);ax.grid(axis='x',color='#e2e9ed')
        for spine in ax.spines.values():spine.set_visible(False)
    fig.text(.04,.045,'时间单位为毫秒。左侧放大前 100 毫秒。每 2 毫秒检查一次，触地后标为紫色。',color='#425974',fontsize=10)
    fig.savefig(OUT/'timeline.png',dpi=140)
    plt.close(fig)

def main():
    d=json.loads((OUT/'data.json').read_bytes())
    assert d['source']==digest(ROOT/'results.json')
    rows=d['cases']
    with np.load(OUT/'signals.npz') as z:
        ids=z['ids'];signals=z['traces']
    assert list(ids)==[r['index'] for r in rows]
    timeline(ids,signals)
    with (OUT/'cases.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f)
        w.writerow('编号 夹回时刻ms 下次发令间隔ms 首次张开间隔ms 控制方式 稳接 首次失力ms 触地 曾完全脱离 终点双指受力 失效采样点'.split())
        for r in rows:
            for mode,name in zip(MODES,TITLES):
                s=r[mode]
                w.writerow([r['index'],r['contact_ms'],r['next_ms'],r['open_ms'],name,
                            s['stable'],s['loss_ms'],s['ground'],s['detached'],s['end_grip'],s['bad_samples']])
    bad=[r for r in rows if not r['original']['stable']]
    assert len(bad)==37 and all(x['original']['loss_ms']==x['lock']['loss_ms'] for x in rows)
    assert [x['index'] for x in rows if not x['original']['stable'] and x['anchor']['stable']]==[238]
    assert [x['index'] for x in rows if x['original']['ground']!=x['lock']['ground']]==[50]
    lines=['# V137 夹持稳定性复核','',
        '60 次有效夹回中，23 次持续稳接，14 次短暂失力但未触地且在一秒末恢复夹持，23 次触地。短暂失力仍按原标准计为失败。','',
        '本次只诊断 V137 已经发生的动作，未新增或复用正式测试，不更新训练集和模型分数。原始 256 次随机撞脱中，专家有解 103 次。其中 16 次漏抓、27 次接触未达标均不属于本次 60 次夹回。其余 153 次不计分，含 5 次模型独立成功。','',
        '![同次夹回的时间对照](timeline.png)','',
        '以首次有效双指夹持为零点，按原指令跑完当前控制周期，再从完全相同的物理状态分支。时刻 0 至 1,000 ms 每 2 ms 检查一次，含首尾共 501 点。每侧手指至少有一个接触点法向力达到 0.05 N，且没有触地，全部点通过才算稳接。归档的每个原始接触点和控制指令都已复核。','',
        '| 夹回后前 10 条指令 | 连续稳接 | 原失败变成功 | 原成功变失败 | 触地 |',
        '|---|---:|---:|---:|---:|']
    for mode,name in zip(MODES,TITLES):
        win=sum(r[mode]['stable'] for r in rows)
        gain=sum(r[mode]['stable'] and not r['original']['stable'] for r in rows)
        loss=sum(not r[mode]['stable'] and r['original']['stable'] for r in rows)
        ground=sum(r[mode]['ground'] for r in rows)
        lines.append(f'| {name} | {win}/60 | {gain} | {loss} | {ground} |')
    lines+=['','持续夹紧只改第 7 通道为原夹紧值，未加大最大夹持力。保持位置用原位置控制器替代前 6 个动作通道，仍受物理约束。前 10 步结束后各分支都采用原有位置保持规则。分支使用既有动作，不让模型根据改动后的画面重新决策。','',
        '## 从哪里开始查','',
        '- 37 次失力中，10 次发生在下一条指令能起作用之前，其中 7 次后来触地。下一步应比较接触前的相对运动和合爪时刻。','- 10 次发过张开指令，其中 9 次先失力再张开。全部改为夹紧后，37 次首次失力时间不变。编号 50 原先触地，持续夹紧后恢复了夹持，但仍有失力，无法通过严格验收。','- 提前保持手部位置让编号 238 通过，同时令 5 个原来成功的样本失败。暂不建议直接部署这项改动。','',
        '若后续修改模型，应用新随机撞脱独立验收，以专家有解样本中的一秒稳接率为主要指标。另看漏抓、无效接触与夹回后失力的变化，防止因只剩容易的样本而高估效果。','',
        '[逐条对照](cases.csv) · [逐采样点和控制量](signals.npz) · [重放日志](replay.log) · [回归测试](tests.log) · [原验收报告](../results.md)','',
        'signals.npz 的 traces 按编号、控制方式、时间、通道排列。通道依次为机器人接触数、地面接触数、红球接触数、双指有效受力、左指最大法向力 N、右指最大法向力 N、夹爪开度 mm。actions 为分支开始后 50 步的七维指令。时间起点见逐条对照表中的下次发令间隔。','',
        '```powershell','python scripts/hold137.py','python -m pytest tests/test_hold137.py -q','python scripts/report_hold137.py','```']
    (OUT/'report.md').write_text('\n'.join(lines),encoding='utf8')

if __name__=='__main__':main()
