"""Summarise V128 diagnostic results without changing policy or source data."""
from probe131 import ROOT,OUT,read,csv,np,sha

def pixels(root=ROOT):
    windows=[];starts=[];cold=[]
    for side in ('local','prepared'):
        for suffix in ('pixels','repeat'):
            with (root/'audit131'/f'{side}-{suffix}.csv').open() as f:rows=list(csv.DictReader(f))
            if suffix=='pixels':cold+=rows
            else:
                windows.extend(x for x in rows if x['kind']=='window')
                starts.extend(x for x in rows if x['kind']=='batch_start')
    assert len(windows)==len(cold)==3360 and len(starts)==420
    assert len(set(r['id'] for r in starts))==420
    for i in range(0,len(windows),8):
        group=windows[i:i+8]
        assert len({x['id'] for x in group})==1 and np.all(np.diff([int(x['ms']) for x in group])==20)
    assert [(x['id'],x['ms']) for x in cold]==[(x['id'],x['ms']) for x in windows]
    return cold,windows,starts

def report():
    stats=read(OUT/'summary.json');cold,w,s=pixels()
    with (OUT/'pixels.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(w[0]));writer.writeheader();writer.writerows(w+s)
    issue=[x for x in s if int(x['max'])>1]
    with (OUT/'probe.csv').open(encoding='utf-8-sig') as f:
        probe=[x for x in csv.DictReader(f) if x['method']=='latent']
    with (ROOT/'forecast115/index.csv').open(encoding='utf-8-sig') as f:idx=list(csv.reader(f))[1:]
    assert all(r[26]=='训练' for r in idx if r[0] in {x['id'] for x in issue})
    lines=['# V128 训练数据和感知误差复核','',
        '两台机器按控制表重放了 10,000 条训练轨迹和 500 条验证轨迹。控制、机器人观测和物理标签核对通过。现有证据不支持因标签错误而重做整套数据。少数画面有渲染差异，部分预测目标已跨过夹回时刻。','',
        '## 物理重放','',
        '本机 4,200 条，远程机 6,300 条。按编号、脱手状态及视频哈希去重。逐条核对视频文件哈希、逐帧表与控制时钟、实际动作及追抓状态。按 80 克撞击、完全脱离至少 20 ms、最大间隙至少 1 mm、空中夹回且 501 个采样点持续夹持无触地检查。54 维观测与重放结果的最大绝对差为 0。','',
        f"重新计算 {stats['steps']:,} 个追抓窗口及后续保持阶段的标签。按当前时刻的夹爪坐标系表达未来圆柱位置和轴线，圆柱两端视为等价。位置最大差 {stats['maximum'][1]*1000:.3g} mm，相对速度最大差 {stats['maximum'][3]:.3g} m/s，轴向单位向量最大差 {max(stats['maximum'][2],stats['maximum'][4]):.3g}。",'',
        '首轮诊断中，速度复算曾混用手部质心与刚体原点，改为同一坐标基准后再用雅可比矩阵交叉核对。另曾误把全追抓段与完全脱离段的最大间隙视为相同。两者在 336 条记录上不同，分开核对后通过。原数据没有改写。','',
        '## 图像抽查','',
        f"核对了全部 420 个原生 1024 输入缓存的校验值。每批随机抽 1 条，重新渲染夹回前最后 8 帧，比较模型实际使用的 64×64 全局图与 96×96 手部细节。首次重渲染有 {sum(int(x['global_diff'])+int(x['tile_diff'])>0 for x in cold)} 帧存在差异。预热后 {sum(int(x['sum'])==0 for x in w)}/3360 帧逐值一致，其余每帧至多 {max(int(x['global_diff'])+int(x['tile_diff']) for x in w)} 个通道值有差异，最大差 {max(int(x['max']) for x in w)}/255。与窗口内所有帧按绝对差之和比较，{sum(int(x['nearest_offset'])==0 for x in w)}/3360 帧最近的是正确时刻。没有对全部原始视频逐像素重解码。",'',
        f"另外复核每批第一条记录的首帧（脱手前 140 ms）。其中 {len(issue)} 帧最大差超过 1/255，最大为 {max(int(x['max']) for x in s)}/255，集中在两台机器起始批次，与渲染器冷启动现象一致。尚未证明会影响动作。后续重建缓存时应先预热。编号为 "+'、'.join(x['id'] for x in issue)+'。','',
        '## 模型信息量','',
        '冻结 V128 的一份 catch.pt。只用训练集 56,916 个追抓窗口拟合线性岭回归，在 500 条验证轨迹的 2,774 个窗口上测平均误差。每个窗口只用当时及之前 8 帧与同步观测。第一种只看机器人状态和步号，第二种读动作头之前的两组 128 维特征，第三种合并两者。所有归一化仅用训练集。','',
        '| 读数来源 | 当前中心 mm | 20 ms mm | 40 ms mm | 60 ms mm | 当前轴向 ° | 相对速度 m/s | 当前横向偏移向量 mm |',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    for key,title in [('state','机器人状态'),('latent','V128 内部特征'),('combined','状态和内部特征')]:
        m=stats[key]['all']['mean'];lines.append(f'| {title} | '+' | '.join(f'{m[i]:.3f}' for i in (0,1,2,3,4,8,9))+' |')
    close=stats['latent']['close']
    lines+=['',f"专家由开转合的 {close['n']} 个时刻，V128 给出合爪指令 {sum(r['expert_close']=='1' and r['grip_agree']=='1' for r in probe)} 次。此时内部特征的线性读数平均中心误差 {close['mean'][0]:.2f} mm，轴向误差 {close['mean'][4]:.2f}°。开合一致只反映对专家的模仿程度。",'',
        '模型实际只输出七维动作。上述读数反映线性方法能从模型特征恢复的信息，还包含读数方法本身的误差。专家轨迹内部验证无法替代新随机闭环测试，也不能把这些误差直接当作实际夹持偏差。','',
        '## 预测窗口跨越首次双指夹持','',
        '下表统计训练集 56,916 个追抓决策。每个预测时长分别排除目标时刻已夹回的训练窗口并重新拟合线性读数，两列误差均在同一批目标时刻早于夹回的验证窗口上计算。不同预测时长的可用窗口数量不同。','',
        '| 时长 | 恰好夹回 | 已过夹回 | 合计占比 | 可用验证窗口 | 位置误差 mm 原始 → 排除后 | 轴向误差 ° 原始 → 排除后 |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for r in stats['cutoff']:
        a,b=r['original'],r['masked']
        lines.append(f"| {r['ms']} ms | {r['exact']} | {r['after']} | {(r['exact']+r['after'])/56916:.2%} | {r['n']} | {a[0]:.2f} → {b[0]:.2f} | {a[1]:.2f} → {b[1]:.2f} |")
    lines+=['','预测点早于双指夹回也可能已经有单指接触。未来标签记录的是专家实际执行后的状态，不能直接当作无人干预的自由落体。建议在下一次监督学习中只为相应的运动预测损失屏蔽已夹回的目标，保留动作、夹持和全部轨迹。此次未启动 PPO、微调策略或更换权重。','',
        '[重放明细](replayed.csv) · [预热后像素抽查](pixels.csv) · [逐窗口误差](probe.csv) · [数值汇总](summary.json) · [测试](tests.log) · [本机](local.log) · [远程](remote.log)','',
        '复核脚本为 [物理检查](../../scripts/audit131.py)、[图像检查](../../scripts/pixels131.py)、[提取特征](../../scripts/features131.py)、[诊断读数](../../scripts/probe131.py)。先在两台机器的项目根目录分别执行前两项，本机分区名为 local，远程为 prepared。图像检查另加 --repeat 复测。远程提取特征后汇合两端产物，本机执行以下命令。','',
        '```powershell',r'.\.venv\Scripts\python.exe scripts/probe131.py',r'.\.venv\Scripts\python.exe -m pytest tests/test_audit131.py -q',r'.\.venv\Scripts\python.exe scripts/report131.py','```','']
    (OUT/'results.md').write_text('\n'.join(lines),encoding='utf8')
if __name__=='__main__':report()
