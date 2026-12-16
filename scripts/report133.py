"""V133 motion-loss ablation on separate simulation draws, plus matched offline validation."""
from report132 import ROOT,read,sha,verify_model,trials,closing_notes,wilson,difference,np,csv,Path
from train133 import torch,recent_error,vector_cost

OUT=Path('output/mt133')
NAMES={'multi132':'V132','sequence133':'V133'}

def compare_commands():
    with np.load(ROOT/'audit131/features.npz') as f:
        meta=f['meta'];u=f['expert']
    valid=np.isin(meta[:,0],read(ROOT/'forecast115/plan.json')['validation'])
    assert valid.sum()==2774
    tick=torch.from_numpy(meta[valid,1])
    near=torch.from_numpy(meta[valid,2]<=60)
    assert (tick==0).sum()==500 and near.sum()==1493
    answer=[]
    for folder in NAMES:
        with np.load(ROOT/folder/'features.npz') as f:
            np.testing.assert_array_equal(f['meta'],meta)
            assert str(f['model'])==sha(ROOT/folder/'catch.pt')
            d=torch.from_numpy(f['act'][valid,:6]-u[valid,:6])
        d[:,3:]/=.55
        single=vector_cost(d)[near]
        window=vector_cost(recent_error(d,tick))[near]
        answer.append((single.mean().item(),window.mean().item()))
    return answer

def main():
    info=verify_model(ROOT/'sequence133')
    q=read(OUT/'validation.json')
    assert info['weights']==q['weights']
    scores,seeds=trials(NAMES,OUT)
    a,b=scores
    with (OUT/'timing.csv').open() as f:times=list(csv.DictReader(f))
    timing_seeds=set(int(r['seed']) for r in times)
    assert len(timing_seeds)==16 and not seeds.intersection(timing_seeds)
    assert all(0<float(x['input_ms'])+float(x['gpu_ms'])<=float(x['action_ms'])+1.e-6 for x in times)
    ms=np.array([float(x['action_ms']) for x in times])
    v,lo,hi=difference(b['won'],b['eligible'],a['won'],a['eligible'])
    lines=['# V133 连续动作损失实验','',
        f"V133 在专家能稳接的 {b['eligible']} 次撞脱中主动夹回 {b['active']} 次，稳满一秒 {b['won']} 次，稳接率 {b['rate']:.2%}。相比 V132 变化 {v:+.2f} 个百分点，差值的 95% 区间为 {lo:+.2f} 至 {hi:+.2f} 个百分点。"+('区间包含零，尚无法确认改善或退步。' if lo<=0<=hi else '需用新随机输入复验。'),'',
        '## 新随机撞脱测试','',
        'V132 只读历史验收记录。V133 独立生成 256 次新撞脱，所有种子、脱手状态与旧轮次及训练记录隔离。按专家能重新夹住并稳满一秒的记录计分。其余单列，未找到专家解不代表物理上不可能。独立稳接指未计分记录中模型成功的次数。','',
        '| 权重 | 主动夹回 / 计分 | 夹回后稳住 | 稳接 / 计分 | 稳接率 | 95% 区间 | 未计分 | 独立稳接 | 全部稳接 |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for name,r in zip(NAMES.values(),scores):
        l,h=wilson(r['won'],r['eligible'])
        lines.append(f"| {name} | {r['active']}/{r['eligible']}（{r['active']/r['eligible']:.2%}） | {r['won']/r['active']:.2%} | {r['won']}/{r['eligible']} | {r['rate']:.2%} | {l:.2%} 至 {h:.2%} | {r['unscored']} | {r['other_success']} | {r['won']+r['other_success']}/256 |")
    lines+=['','训练初始权重 V128 的历史稳接率为 37/111（33.33%）。各轮样本不同，差值区间采用独立样本 Newcombe–Wilson 方法。','',
        '| 权重 | 漏抓 | 接触未达标 | 夹回后失稳 | 其中 40 ms 内失力 | 横向偏差 mm | 角度偏差 ° | 相对速度 m/s |',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    for name,r in zip(NAMES.values(),scores):
        lines.append(f"| {name} | {r['counts'].get('miss',0)} | {r['counts'].get('invalid',0)} | {r['lost']} | {r['early']} | {r['radial']:.2f} | {r['angle']:.2f} | {r['speed']:.3f} |")
    lines+=['','后三项取有效夹回时的中位数。80 克红球撞脱，圆柱连续完全脱离至少 20 ms 且指垫最大间隙至少 1 mm，触地前主动重新开合夹回。双指持续受力且无触地，从首次有效夹持起每 2 ms 一次共 501 点。接触后网络继续控制 10 步，再由原位置保持器接手。全部计分记录与模型独立成功记录均按指令物理重放。']
    lines+=closing_notes(ROOT,NAMES,read)
    lines+=['','## 这次改了什么','',
        '从同一 V128 权重开始，沿用 V132 的 10,000 条训练轨迹、500 条内部验证轨迹、16 层宽 512 网络、种子、学习率、训练轮数与权重选择规则。只替换平移与旋转的训练损失。开合损失、27 维辅助目标、首次有效夹持时间筛选保持一致。','',
        '原版逐通道计算 Smooth L1。新版对平移、旋转分别按范围 1 和 0.55 归一化，计算三维均方根误差，再用平滑函数 ρ(x) = √(x² + 0.2²) − 0.2，取两组均值。','',
        '- 65% 来自全程单步动作。','- 35% 来自首次夹回前 3 步与之后 2 步。每个时刻取最近最多三步的有符号指令误差，求和后除以实际步数的平方根，再计算相同的向量损失。连续向同一方向偏离会累积。窗口不跨轨迹。','',
        '这里累加的是归一化控制指令误差，无法直接等同于机械臂的真实位移或旋转。模型每次仍只输出当前一步动作。预期效果必须通过物理闭环判断。','',
        f"训练 {info['epochs']} 轮，用时 {info['seconds']/60:.1f} 分钟，GPU 峰值分配 {info['gpu_MB']} MiB。第 {info['best']} 轮在原验证指标上最低，因此导出该轮。第 0 行是微调前。原验证指标包含原版运动损失和夹爪损失，仍用于选择权重，不能与新训练损失的数值直接相减。",'',
        '| 轮次 | 新运动损失 | 原验证指标 | 专家合爪时模型合爪 / 705 | 辅助头当前中心 mm | 当前轴向 ° |',
        '|---|---:|---:|---:|---:|---:|']
    for r in info['history']:
        lines.append(f"| {r['epoch']} | {r['sequence_motion']:.5f} | {r['action']:.5f} | {r['close']} | {r['xyz0_mm']:.2f} | {r['axis0_deg']:.2f} |")
    lines+=['','## 用同一批内部验证观测检查动作','',
        '两种权重用相同的历史图像和机器人观测，比较 500 条专家轨迹。前两列是夹回前最后 60 ms 内的 1,493 个窗口，按新版向量误差计算等权平均。最后三列从内部特征用岭回归估算，读数方法只使用训练集拟合，含方法自身的误差。所有这些数值仅用于离线诊断。','',
        '| 权重 | 单步损失 | 连续窗口损失 | 合爪一致 / 705 | 当前中心 mm | 当前轴向 ° | 40 ms 后中心 mm |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for name,(point,window) in zip(NAMES.values(),compare_commands()):
        x=q[name];m=x['all']['mean']
        lines.append(f"| {name} | {point:.5f} | {window:.5f} | {x['close']['agree']} | {m[0]:.2f} | {m[4]:.2f} | {m[2]:.2f} |")
    lines+=['','## 推理和证据','',
        '独立进程只加载一份 catch.pt。输入包括 8 张间隔 20 ms 的 1024×1024 全臂 RGB 图、同步的 8×54 维机器人状态和步号，输出平移、旋转及开合共 7 维。辅助预测头已移除，推理不使用真值和专家动作。','',
        f"RTX 5070 预传图像，另测 16 次独立撞脱、{len(ms)} 条决策。从取图到输出指令中位数 {np.median(ms):.2f} ms，P95 为 {np.percentile(ms,95):.2f} ms，超过 20 ms 共 {sum(ms>20)} 次。仿真在推理时暂停，未验证实机。",'',
        f"新权重 SHA-256 为 `{info['weights']}`。",'',
        '[权重](../../results/heavy61_delivery/sequence133/catch.pt) · [训练记录](../../results/heavy61_delivery/sequence133/fit.json) · [闭环明细](trials.csv) · [离线验证](validation.csv) · [耗时](timing.csv) · [回归测试](tests.log) · [新损失代码](../../scripts/train133.py) · [训练日志](train.log) · [试跑](pilot.log)','',
        '```powershell',r'.\.venv\Scripts\python.exe -m pytest tests/test_sequence133.py tests/test_multi132.py -q',r'.\.venv\Scripts\python.exe scripts/score132.py --sequence',r'.\.venv\Scripts\python.exe scripts/report133.py','```','']
    (OUT/'results.md').write_text('\n'.join(lines),encoding='utf8')
if __name__=='__main__':main()
