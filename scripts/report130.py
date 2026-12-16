"""Single-decision intervention audit. All group statistics refer to training only."""
from pathlib import Path
import csv,numpy as np
from verify119 import read
from collections import Counter

def training_notes(info,ledger,all_won,all_lost,changed,grip_timing,ms):
    root=Path('results/heavy61_delivery')
    out=Path('output/rl130')
    rows=ledger['groups']
    mixed=[r for r in rows if 0<sum(r['rewards'])<8]
    assert len(mixed)==info['mixed']
    def stage(r):
        b=r['reference'];p=b['pivot']
        return '首次决策' if not p else '首次夹持后' if p>=b['reach'] else '追赶及合爪'
    outcome=dict(stable='稳接',invalid='接触未达标',miss='漏抓',lost='夹回后失稳')
    counts=Counter(stage(r) for r in rows)
    active=Counter(stage(r) for r in mixed)
    same=sum(len(set(a[6] for a in r['probes']))==1 for r in mixed)
    with (out/'interventions.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f)
        w.writerow('训练编号 参考结果 探索时刻ms 阶段 分支 x y z rx ry rz 开合 结果 奖励 优势值 分叉状态哈希'.split())
        for r in rows:
            b=r['reference']
            for i,(a,k,y) in enumerate(zip(r['probes'],r['kinds'],r['rewards']),1):
                w.writerow([r['id'],outcome[b['kind']],b['pivot']*20,stage(r),*([i]+a),
                            outcome[k],y,(8*y-sum(r['rewards']))/7,b['pivot_state']])
    with (out/'interventions.csv').open(encoding='utf-8-sig') as f:
        saved=list(csv.DictReader(f))
    assert len(saved)==4000 and sum(float(r['优势值'])!=0 for r in saved)==8*len(mixed)
    steps=sum(b.get('steps',0) for b in ledger['history'])
    lines=['','## 为什么改成只给一步反馈','',
        'V129 在 28 次主动夹回后失稳的记录中，有 8 次在下一条指令发出前或同时就失力。只修改夹住以后的动作来不及解决这部分问题。本次从 V128 继续训练，未覆盖 V119、V128 或 V129。','',
        '每个训练起点先用当前策略跑一条参考轨迹，选择一个实际执行过的决策时刻。候选包括追赶首步、合爪前后、接触前最后一步和仍在夹持时的首次后续决策。参考轨迹只用于训练时选择时刻，未作为第九条样本计分。','',
        '八个分支在该时刻之前执行相同指令，并核对关节位置、速度和输入。只在选中的这一步对平移、旋转、开合采样，之后各自根据新画面和机器人观测继续闭环控制。终局稳接一秒得 1 分，其余得 0 分。每条分支的奖励减去另七条的平均分，PPO 只用这一步的动作计算损失。没有给距离、姿态或接触单独加分。','',
        '同一步内的七个通道仍一起改变。后续指令会随新观测变化。这个实验能检验某一步的不同选择是否影响最终结果，无法单独证明某个通道是失稳原因。','',
        '## 训练复核','',
        f"从此前 PPO 未使用的训练记录抽取 {len(rows)} 个起点，共 {info['episodes']:,} 个分支。{len(mixed)} 组有成有败，{all_won} 组全成，{all_lost} 组全败。{same} 组在探索时刻八次开合指令完全相同，改变运动也能得到不同结果。",'',
        '| 参考轨迹所处阶段 | 训练起点 | 有成有败 |','|---|---:|---:|']
    for k in ('首次决策','追赶及合爪','首次夹持后'):
        lines.append(f'| {k} | {counts[k]} | {active[k]} |')
    lines+=['',f"八分支共执行 {info['decisions']:,} 条网络指令（含重复前缀），其中 {8*len(mixed)} 条决策获得非零优势值。共 {steps} 次参数更新，用时 {info['seconds']/60:.1f} 分钟。裁剪区间 0.85 至 1.15，KL 惩罚系数 0.015。视觉、时序、动作一起更新。训练分支不计入闭环成绩。",'',
        '### 失稳时间','',
        '| 权重 | 夹回后失稳 | 下条指令前或同刻失力 | 20 ms 内失力 | 40 ms 内失力 | 200 ms 后失力 |',
        '|---|---:|---:|---:|---:|---:|']
    for d in ('branch128','focus129','step130'):
        data=read(root/d/'results.json')
        losses=[r['model'] for r in data['rows'] if r['eligible'] and r['model']['active'] and not r['model']['stable']]
        t=np.array([m['first_loss_ms'] for m in losses])
        lines.append(f"| {d} | {len(t)} | {sum(m['first_loss_ms']<=m['wait'] for m in losses)} | {(t<=20).sum()} | {(t<=40).sum()} | {(t>200).sum()} |")
    lines+=['','时间从有效双指接触开始计算，各列可能重叠。V129 仅使用其独立测试存档。','',
        '## 夹回时的姿态','',
        '| 权重 | 结果 | 次数 | 接触前 20 ms 横向偏差 mm | 接触前 20 ms 角度偏差 ° | 接触时横向偏差 mm | 接触时角度偏差 ° | 接触时相对速度 m/s |',
        '|---|---|---:|---:|---:|---:|---:|---:|']
    from report_contact16 import load_traces,med
    for d in ('branch128','step130'):
        traces=load_traces(root/d,set())
        for label in ('稳接','失稳'):
            sample=[r for r in traces if (r['kind']=='稳接')==(label=='稳接')]
            values=[med(sample,k) for k in ('pre_mm','pre_deg','radial','angle','speed')]
            lines.append(f"| {d} | {label} | {len(sample)} | "+' | '.join(f'{v:.3f}' for v in values)+' |')
    lines+=['','以上均为中位数，仅统计有效主动夹回。两轮失稳记录的横向和角度偏差均较大，差异在首次夹持前 20 ms 已经出现。观察到的关联无法区分位置和角度各自的因果贡献。','',
        '## 运行记录','',
        '首次正式运行在首批更新前发现输入不一致。保留中断日志，改为复用参考轨迹在分叉时的真实观测，避免再次渲染。保留逐项相等检查，修正后独立试跑的 80 次终局判定全部通过原评测程序复核。随后从 V128 重新开始正式训练。','',
        '独立推理只加载一个 catch.pt，使用 8 张连续原生 1024×1024 全臂 RGB 图、同步的 8×54 维机器人观测和步号。每 20 ms 输出平移、旋转和开合共 7 维动作，无探索、专家标签或未来观测。','',
        f"RTX 5070 另测 16 次随机撞脱，逐帧预传，共 {len(ms)} 次决策。从取图到动作输出中位数 {np.median(ms):.2f} ms，P95 为 {np.percentile(ms,95):.2f} ms，超过 20 ms 共 {(ms>20).sum()} 次。仿真在推理时暂停，未验证实机。",'',
        '[闭环明细](trials.csv) · [训练分支](interventions.csv) · [离线动作差异](action-diff.json) · [计时](timing.csv) · [回归测试](tests.log) · [首次中断](first-run.log) · [试跑](pilot-fixed.log) · [选步代码](../../scripts/step130.py) · [训练代码](../../scripts/branch128.py) · [新权重](../../results/heavy61_delivery/step130/catch.pt)','',
        '```powershell',r'.\.venv\Scripts\python.exe -m pytest tests/test_step130.py tests/test_branch128.py tests/test_reinforce127.py -q',
        r'.\.venv\Scripts\python.exe scripts/action_diff128.py --step',r'.\.venv\Scripts\python.exe scripts/report128.py --step','```','']
    return lines
