"""Generate a worked PPO example directly from the training branches."""
import numpy as np
from collections import Counter

def closing_notes(root,names,read):
    lines=['','## 合爪时机复核','',
           '统计主动从开到合的指令时刻，按脱手后的仿真时钟计时。下列项目可能重叠。','',
           '| 模型 | 20 ms 首次合爪 / 接触未达标 | 20 ms 首次合爪 / 稳接 | 脱离不足 20 ms / 接触未达标 | 最后合爪晚于专家 / 漏抓 |',
           '|---|---:|---:|---:|---:|']
    for key,title in names.items():
        rows=read(root/key/'audit/replay.json')['rows']
        n=Counter(r['category'] for r in rows)
        early=Counter(r['category'] for r in rows if r['model']['close'][:1]==[20])
        brief=sum(r['category']=='invalid' and r['model']['free']<20 for r in rows)
        late=sum(1 for r in rows if r['category']=='miss' and r['model']['close'] and
                 r['expert']['close'] and r['model']['close'][-1]>r['expert']['close'][-1])
        lines.append(f"| {title} | {early['invalid']}/{n['invalid']} | {early['stable']}/{n['stable']} | {brief}/{n['invalid']} | {late}/{n['miss']} |")
    return lines+['','首次合爪早也可能稳接。模型和专家执行的轨迹不同，仅凭最后合爪时间差无法推断提前或延迟合爪的效果。']

def training_notes(info,ledger,all_won,all_lost,changed,grip_timing,ms):
    group=next(r for r in ledger['groups'] if sum(r['rewards'])==2)
    outcomes=dict(invalid='接触未达标',stable='稳接一秒',miss='未夹到',lost='夹回后失稳')
    lines=['','## PPO 如何更新这一份模型','',
        '原来的 16 层、宽度 512 的网络已学过专家示范。第一轮单分支 PPO 每次脱手只尝试一次，每批 32 次不同脱手，用其他 31 次的平均分作比较。上一轮改成同一次脱手试 8 次，可以在相同起点比较不同动作。没有额外训练价值网络。','',
        '本轮从上一轮的完整权重接着训练。324 条训练记录在上轮既有稳接，又有漏抓或无效接触。另选 176 条此前 PPO 未使用的训练记录。未新增专家示范，未将测试记录用于训练。保持上一轮的损失、学习率和探索幅度。','',
        '1. 用原有训练记录还原到红球撞脱的时刻，核对关节位置和速度哈希。后续不读取专家的追抓动作。每个分支从相同的 8 帧和机器人状态开始，各自用最新观测每 20 毫秒决策一次。',
        '2. 训练时在三维平移和三维旋转上加高斯扰动，标准差按归一化指令为 0.08、0.08、0.045、0.04、0.04、0.04。按网络给出的概率抽取夹爪开合，温度 0.95。实际执行前限制动作幅度，计算概率时用限幅前的样本。',
        '3. 主动夹回且稳满一秒得 1 分，否则 0 分。距离、角度、速度不额外加分。每个分支的得分减掉同组另外七次的平均分，得到这一串决策的优势值。同组全成或全败时优势都为零。',
        '4. PPO 比较更新前后同一观察下所抽动作的概率比。正优势推动概率上升，负优势推动概率下降。损失采用 0.85 至 1.15 的裁剪区间，加 0.015 倍 KL 惩罚，抑制一次改得太多。这个范围不限制机械臂的位移，也不保证概率比一定落在区间内。',
        '5. 每批 10 组、80 次尝试，AdamW 最多更新两次。若再次更新前平均 KL 超过 0.025 就跳过第二步。梯度回传到视觉、时序和动作模块。','',
        f"### 真实训练例子 {group['id']}",'',
        '下表的开合只列前六个控制周期，开为张开，合为闭合。每条还包含六维运动，运动和后续画面也随分支改变。','',
        '| 分支 | 前六步或提前结束 | 首次合爪 | 结果 | 奖励 | 优势值 |',
        '|---:|---|---:|---|---:|---:|']
    for i,(jaw,kind,r) in enumerate(zip(group['grip'],group['kinds'],group['rewards']),1):
        start=str(jaw.find('C')*20)+' ms' if 'C' in jaw else '无'
        text=jaw[:6].replace('C','合').replace('O','开')
        lines.append(f"| {i} | {text} | {start} | {outcomes[kind]} | {r} | {8*r-sum(group['rewards']):+d}/7 |")
    history=ledger['history']
    steps=sum(x.get('steps',0) for x in history)
    lines+=['','成功分支的比较对象中只有一次成功，所以优势为 1 − 1/7。失败分支的比较对象中有两次成功，所以优势为 0 − 2/7。整条分支上每次网络决策都分到同一个优势值，无法单独确定哪一步、哪一维动作起了关键作用。','',
        f"本轮共 {info['releases']} 个起点 × 8 = {info['episodes']:,} 次训练尝试，{info['mixed']} 组有成有败，{all_won} 组全成，{all_lost} 组全败。{changed} 组的首步动作有变化，{grip_timing} 组的首次合爪时刻有差异（含未合爪）。共 {info['decisions']:,} 次网络决策、{steps} 步参数更新、{info['rewards']:,} 次得分，用时 {info['seconds']/60:.1f} 分钟。分支共用起点且带探索噪声，训练得分不能当作独立测试成功率。",'',
        '首次试跑的日志误把参数名写成实验名。修正后重新试跑，对 80 条分支逐一用原评测代码复核终局判定。正式训练从上一轮权重开始，试跑权重和试跑起点均未使用。','',
        '## 推理与证据','',
        '独立进程只加载一份 catch.pt。输入为最近 8 帧间隔 20 ms 的 1024×1024 原生 RGB 图、8×54 维机器人观测和步号，输出三维平移、三维旋转和夹爪开合。推理关闭随机探索，每次只执行一个动作。仿真器负责识别脱手时刻和验收接触，专家只用于判定测试是否计分。','',
        f"RTX 5070 预先逐帧传图，另抽 16 次新撞脱、{len(ms)} 次决策计时。取图至输出动作中位数 {np.median(ms):.2f} ms，P95 为 {np.percentile(ms,95):.2f} ms，超 20 ms 共 {(ms>20).sum()} 次。仿真在推理时暂停，未验证实机。",'',
        '[测试明细](trials.csv) · [动作差异](action-diff.json) · [延迟](timing.csv) · [回归测试](tests.log) · [试跑](pilot-fixed.log) · [选择训练记录](../../scripts/focus129.py) · [分支仿真](../../scripts/branch128.py) · [PPO 损失](../../scripts/reinforce127.py) · [训练记录](../../results/heavy61_delivery/focus129/training.json) · [单文件权重](../../results/heavy61_delivery/focus129/catch.pt)','',
        '```powershell',r'.\.venv\Scripts\python.exe -m pytest tests/test_focus129.py tests/test_branch128.py tests/test_reinforce127.py -q',
        r'.\.venv\Scripts\python.exe scripts/action_diff128.py --focus',r'.\.venv\Scripts\python.exe scripts/report128.py --focus','```','']
    return lines
