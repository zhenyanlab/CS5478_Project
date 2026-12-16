"""Verify the random start, report pretraining, offline diagnostics and new physical trials."""
from report132 import ROOT,read,sha,verify_model,trials,wilson,difference,np,csv,Path
from report135 import audit_decisions

NAMES={'choice135':'V135','scratch137':'V137'}
OUT=Path('output/mt137')

def main():
    info=verify_model(ROOT/'scratch137')
    q=read(OUT/'validation.json')
    assert info['weights']==q['weights']
    agreement,losses,switch,conflict=audit_decisions(NAMES,OUT)
    pre=info['pretraining']
    pos0,speed0=pre['motion'][0]
    pos1,speed1=pre['motion'][1]
    selected=info['history'][info['best']]
    scores,seeds=trials(NAMES,OUT)
    a,b=scores
    with (OUT/'timing.csv').open() as f:times=list(csv.DictReader(f))
    timing_seeds=set(int(r['seed']) for r in times)
    assert len(timing_seeds)==16 and not seeds.intersection(timing_seeds)
    assert all(0<float(x['input_ms'])+float(x['gpu_ms'])<=float(x['action_ms'])+1.e-6 for x in times)
    ms=np.array([float(x['action_ms']) for x in times])
    v,lo,hi=difference(b['won'],b['eligible'],a['won'],a['eligible'])
    lines=['# V137 从零预训练与空中重抓验收','',
        f"在专家能稳接的 {b['eligible']} 次新撞脱中，V137 主动夹回 {b['active']} 次，稳满一秒 {b['won']} 次，稳接率 {b['rate']:.2%}。比 V135 变化 {v:+.2f} 个百分点，差值的 95% 区间为 {lo:+.2f} 至 {hi:+.2f} 个百分点。"+('区间包含零，尚无法确认改善或退步。' if lo<=0<=hi else '仍需用新的随机输入复验。'),'',
        '## 独立闭环验收','',
        'V135 读取历史记录。V137 在独立进程用真实连续图像验证单权重推理，再运行 256 次新随机撞脱，按出现顺序计数。两轮未复用种子和脱手状态。专家找不到稳接方案的记录不计分，其中模型成功的单列为独立稳接。差值区间按独立样本 Newcombe–Wilson 方法计算。','',
        '| 权重 | 主动夹回 / 计分 | 夹回后稳住 | 稳接 / 计分 | 稳接率 | 95% 区间 | 未计分 | 独立稳接 | 全部稳接 |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for name,r in zip(NAMES.values(),scores):
        l,h=wilson(r['won'],r['eligible'])
        lines.append(f"| {name} | {r['active']}/{r['eligible']} | {r['won']/max(1,r['active']):.2%} | {r['won']}/{r['eligible']} | {r['rate']:.2%} | {l:.2%} 至 {h:.2%} | {r['unscored']} | {r['other_success']} | {r['won']+r['other_success']}/256 |")
    lines+=['','V128 的历史结果为 37/111（33.33%）。成功需满足 80 克红球撞脱、完全脱离至少 20 ms、指垫最大间隙至少 1 mm、触地前主动开合夹回。双指持续受力且无触地，每 2 ms 核对一次，满一秒共 501 点。夹回后模型继续控制 10 步，再由原位置保持器接手。计分记录和独立成功均已重放。','',
        '| 权重 | 脱手后 20 ms 首次合爪 | 其中稳接 | 漏抓 | 接触未达标 | 夹回后失稳 | 其中 40 ms 内失力 | 横向偏差 mm | 角度偏差 ° | 相对速度 m/s |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for (folder,name),r in zip(NAMES.items(),scores):
        audit=read(ROOT/folder/'audit/replay.json')['rows']
        assert len(audit)==r['eligible']
        early=[x for x in audit if x['model']['close'][:1]==[20]]
        won=sum(x['category']=='stable' for x in early)
        lines.append(f"| {name} | {len(early)}/{len(audit)} | {won}/{len(early)} | {r['counts'].get('miss',0)} | {r['counts'].get('invalid',0)} | {r['lost']} | {r['early']} | {r['radial']:.2f} | {r['angle']:.2f} | {r['speed']:.3f} |")
    lines+=['','后三列为有效主动夹回时的中位数。独立测试中的运动和合爪动作都会变化，不能只凭合爪时刻解释结果。','',
        '| 权重 | 完全脱离不足 20 ms / 接触未达标 | 至少两次合爪 / 计分 | 多次合爪后稳接 / 多次合爪 |',
        '|---|---:|---:|---:|']
    for folder,name in NAMES.items():
        audit=read(ROOT/folder/'audit/replay.json')['rows']
        invalid=[x for x in audit if x['category']=='invalid']
        retries=[x for x in audit if len(x['model']['close'])>=2]
        lines.append(f"| {name} | {sum(x['model']['free']<20 for x in invalid)}/{len(invalid)} | {len(retries)}/{len(audit)} | {sum(x['category']=='stable' for x in retries)}/{len(retries)} |")
    lines+=['','完全脱离时间由每 2 ms 的接触记录计算。即使已经发了张开指令，圆柱仍可能碰着一侧手指。合爪次数按指令由开到合的次数统计。','',
        '| 漏抓记录 | 没有合爪 | 首次早于专家 | 首次与专家同刻 | 首次晚于专家 | 其中晚至少 60 ms |',
        '|---|---:|---:|---:|---:|---:|']
    for folder,title in NAMES.items():
        misses=[x for x in read(ROOT/folder/'audit/replay.json')['rows'] if x['category']=='miss']
        gap=np.array([x['model']['close'][0]-x['expert']['close'][0] for x in misses if x['model']['close']])
        lines.append(f"| {title} | {len(misses)-len(gap)} | {sum(gap<0)} | {sum(gap==0)} | {sum(gap>0)} | {sum(gap>=60)} |")
    lines+=['','比较每次漏抓与同一撞脱中成功专家的首次合爪。两者移动轨迹可能不同，无法由此断言提前合爪就能成功。','',
        '## 从零预训练','',
        '本次使用已验收的 10,000 条专家稳接轨迹和 500 条独立内部验证轨迹。V136 微调在首轮前停止。V137 从相同架构的新参数开始，训练入口禁止读取旧权重和旧策略特征缓存，归一化统计量只取训练数据。旧版本只用于训练结束后的比较。','',
        f"随机种子为 {info['seed']}，初始化状态 SHA-256 为 `{info['initial_digest']}`，已在本地独立构造并复核。首次全量运行遇到显存压力，在第一轮结束前停止。随后按像素还原检查，把 238,190 帧全景图缓存压为 8 位，重新初始化并完整运行。",'',
        '同一个模型先学习圆柱和夹爪中心在图像上的位置，再学习夹爪坐标系中的相对 X、Y、Z 和三维相对速度。圆柱相对坐标由物理重放提供，只用于训练监督和评估。预训练用 1,800 步图像定位及 2,500 步运动估计。此后动作损失可继续更新视觉网络。','',
        '| 内部验证指标 | 对应阶段开始前 | 对应阶段结束后 |','|---|---:|---:|',
        f"| 圆柱图像中心误差中位数（原图像素） | {pre['pixel_median'][0]:.2f} | {pre['pixel_median'][1]:.2f} |",
        f"| 三维相对位置平均误差（毫米） | {pos0:.2f} | {pos1:.2f} |",
        f"| 三维相对速度平均误差（米/秒） | {speed0:.3f} | {speed1:.3f} |",'',
        '图像中心使用内部验证的前 2,048 个追抓窗口。位置与速度使用全部 2,774 个追抓窗口，比较预训练模块读数与真值。','',
        f"联合训练选中的第 {info['best']} 轮，训练辅助层对当前相对位置的平均误差为 {selected['xyz0_mm']:.2f} 毫米，速度为 {selected['speed_mps']:.3f} 米/秒，圆柱轴线夹角误差为 {selected['axis0_deg']:.2f} 度。辅助层是在融合特征上训练的，与预训练读数来自不同位置。导出时已移除该层。",'',
        '## 调整损失函数','',
        f"监督训练保留专家动作损失、平移和旋转的连续误差，以及 20、40、60 毫秒的辅助预测。用已有的 59,339 次物理重放比较两种做法。第一种从现在起持续夹紧，第二种继续张开或重新张开，再等 20、40 或 60 毫秒夹紧。沿用同样的六维运动指令。第二种只要有一个时间点稳接就算可行。结果只适用于这些指令组合。",'',
        f"只对能区分两种选择的 24,193 个训练窗口增加开合偏好损失。18,953 个只有张开方案可行，5,240 个只有夹紧方案可行。张开权重从 0.65 降到 {info['open_weight']:.4f}，即 0.65 × 5,240 / 18,953，夹紧仍为 0.65。其余窗口不加这一项。{conflict:,} 个偏好与专家当时的指令不同，专家可能先尝试再重抓。",'',
        '在专家由开转合的前一拍和当拍，对三维相对速度增加权重 0.35 的 Smooth L1 损失。共 28,764 个训练窗口。推理时不需要专家的时间表。初始化、预训练、学习率、轮数和损失均有变化，因此与 V135 的差异不能单独归因于其中某一项。','',
        '## 训练后能读出多准的圆柱位置','',
        '冻结各版本的内部特征，只在训练集拟合线性读数，再用相同的 500 条内部验证轨迹评估。误差包含线性读数本身的误差，不能与预训练模块的直接读数等同。读数工具不参与实际控制。','',
        '| 版本 | X 平均绝对误差 mm | Y mm | Z mm | 三维距离 mm | 相对速度 m/s | 合爪时三维距离 mm |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for name in NAMES.values():
        r=q[name];x,y,z=r['axis_mae_mm'];avg=r['all']['mean']
        lines.append(f"| {name} | {x:.2f} | {y:.2f} | {z:.2f} | {avg[0]:.2f} | {avg[8]:.3f} | {r['close']['mean'][0]:.2f} |")
    lines+=['',
        '## 指令对照','',
        '对 500 条内部验证轨迹使用相同的专家观测。只有一个方案稳接的窗口共 1,140 个。以下统计模型的实际开合输出，不能替代独立闭环成功率。','',
        '| 模型 | 选对 / 1140 | 仅张开方案可行却合爪 | 仅夹紧方案可行却张开 | 20 ms 发合爪 / 500 | 专家合爪时跟随 / 705 |',
        '|---|---:|---:|---:|---:|---:|']
    for title,r in zip(NAMES.values(),agreement):
        lines.append(f"| {title} | {r['correct']} | {r['premature']} | {r['missed']} | {r['close20']} | {q[title]['close']['agree']} |")
    lines+=['',f"在 2,774 个追抓窗口中，两个版本有 {switch['changed']} 个开合决策不同。其中 {switch['gain']} 个从不符合偏好变为符合，{switch['loss']} 个从符合变为不符合。其余变化没有明确偏好。",'',
        '| 模型 | 应继续张开 / 711 | 应重新张开 / 174 | 应从开转合 / 229 | 应保持夹紧 / 26 |',
        '|---|---:|---:|---:|---:|']
    for title,r in zip(NAMES.values(),agreement):
        lines.append(f"| {title} | {r['pursue']} | {r['reopen']} | {r['catch']} | {r['hold']} |")
    lines+=['','## 训练与验收','',
        '采用 16 层、宽 512 的网络，预训练后联合训练 12 轮。下表为内部验证集的概率均方误差，越小越好。辅助预测只在训练和离线验证使用。','',
        '| 方案 | 稳接 / 有效窗口 | 训练平均值误差 | 新模型概率误差 |','|---|---:|---:|---:|']
    for name,(n,ok,prior,model) in zip(('现在夹紧','继续张开','重新张开'),losses):
        lines.append(f"| {name} | {ok}/{n} | {prior:.4f} | {model:.4f} |")
    lines+=['',f"按原动作验证损失选择第 {info['best']} 轮。GPU 峰值分配 {info['gpu_MB']} MiB，训练 {info['seconds']:.1f} 秒。第 0 行是预训练后、联合训练前。",'',
        '| 轮次 | 原验证动作损失 | 合爪前一拍及当拍的相对速度误差 m/s | 专家合爪时跟随 | 专家重新张开时跟随 |','|---|---:|---:|---:|---:|']
    for r in info['history']:
        lines.append(f"| {r['epoch']} | {r['action']:.5f} | {r['near_speed_mps']:.5f} | {r['close']}/{r['closes']} | {r['reopen']}/{r['reopens']} |")
    lines+=['','部署只用一份 catch.pt。输入为 8 张间隔 20 ms 的 1024×1024 全臂 RGB 图、同步 8×54 维机器人状态与步号。输出平移、旋转、夹爪共 7 维。推理不使用未来画面、专家真值或辅助预测头。','',
        f"另在 RTX 5070 上预传图像，测 16 次独立撞脱、{len(ms)} 条决策。取图到输出指令中位数 {np.median(ms):.2f} ms，P95 为 {np.percentile(ms,95):.2f} ms，超过 20 ms 共 {sum(ms>20)} 次。仿真在推理时暂停，未验证实机。",'',
        f"权重 SHA-256 为 `{info['weights']}`。",'',
        '[权重](../../results/heavy61_delivery/scratch137/catch.pt) · [训练记录](../../results/heavy61_delivery/scratch137/fit.json) · [闭环明细](trials.csv) · [开合对照](decisions.csv) · [离线验证](validation.csv) · [三维坐标明细](V137-xyz.csv) · [耗时](timing.csv) · [回归测试](tests.log) · [训练代码](../../scripts/train137.py) · [训练日志](train.log) · [试跑](pilot.log) · [复查步骤](run.md)','']
    (OUT/'results.md').write_text('\n'.join(lines),encoding='utf8')
if __name__=='__main__':main()
