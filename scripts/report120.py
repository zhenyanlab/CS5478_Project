"""Recompute ablation comparisons. No inference and no scoring of old trajectories."""
from pathlib import Path
import csv,json,sys,hashlib
import numpy as np
from collections import Counter
from metrics117 import difference, wilson
from verify119 import read,sha,SHA

def collect(root,out,native=False):
    names=['control120','depth120','wide121','vision122']
    labels=['4 层 × 256 对照','8 层 × 256','8 层 × 512','8 层 × 256，局部高清']
    if native:
        names.append('native16');labels.append('16 层 × 512，原生 1024')
    table='trials123.csv' if native else 'trials120.csv'
    ref=root/'temporal119'
    assert sha(ref/'catch.pt')==SHA
    expected=sha(root/'forecast115'/'plan.json')
    summary={};timing={};train={};trials=[]
    with (root/'forecast115'/'index.csv').open(encoding='utf-8-sig') as f:
        seen=set(r[23] for r in list(csv.reader(f))[1:])
    seeds=set()
    for d in [ref,ref/'black-screen']:
        for r in read(d/'results.json')['rows']:
            seen.add(r['state_sha']);seeds.add(r['seed'])
    gpus={x['name']:x for x in (json.loads(s) for s in (out/'gpu120.txt').read_text(encoding='utf-8-sig').splitlines() if s.startswith('{'))}
    if native:
        g=json.loads((out/'gpu123.txt').read_text(encoding='utf-8-sig'))
        assert g['name']=='native16' and g['calls']==150 and g['diff']<=1e-3
        gpus[g['name']]=g
    for name in names:
        d=root/name
        q=read(d/'checked.json');info=read(d/'fit.json');result=read(d/'results.json')
        assert q['source']==sha(d/'results.json') and sha(d/'catch.pt')==result['model']==info['weights']==gpus[name]['sha']
        assert info['source']==SHA and info['plan']==expected and info['epochs']==4 and info['seed']==1181215
        trials_n=len(result['rows'])
        assert trials_n==256 and len({tuple(r['hit']['joints']) for r in result['rows']})==trials_n
        for r in result['rows']:
            assert r['seed'] not in seeds and r['state_sha'] not in seen
            seen.add(r['state_sha']);seeds.add(r['seed'])
            m=r['model']
            trials.append([name,r['index'],int(r['eligible']),int(m['active']),int(m['stable']),m.get('free_ms'),m.get('gap_mm'),m.get('first_loss_ms'),r['state_sha']])
        scored=[v['model'] for v in result['rows'] if v['eligible']]
        assert len(scored)==q['eligible'] and sum(v['stable'] for v in scored)==q['won']
        assert sum(v['active'] for v in scored)==q['active']
        q['lost40']=sum(1 for v in scored if v['active'] and not v['stable'] and v['first_loss_ms']<=40)
        q['lost100']=sum(1 for v in scored if v['active'] and not v['stable'] and v['first_loss_ms']<=100)
        audit=read(d/'audit/replay.json')
        assert audit['source']==q['source']
        assert [r['index'] for r in audit['rows']]==[r['index'] for r in result['rows'] if r['eligible']]
        assert all(a['expert']['stable_contact'] for a in audit['rows'])
        assert Counter(r['category'] for r in audit['rows'])==q['counts']
        with (d/'independent.csv').open(encoding='utf-8-sig') as f:
            counts=Counter(int(r[0]) for r in list(csv.reader(f))[1:])
        assert dict(counts)=={r['index']:501 for r in result['rows'] if not r['eligible'] and r['model']['stable']}
        active=[a['model'] for a in audit['rows'] if a['category'] in ('stable','lost')]
        q['radial']=np.median([a['contact'][-1]['radial_mm'] for a in active])
        q['angle']=np.median([a['contact'][-1]['angle'] for a in active])
        q['retry']=sum(len(a['model']['close'])>=2 for a in audit['rows'] if a['category']=='stable')
        summary[name]=q;train[name]=info
        with (d/'timing.csv').open() as f:rs=list(csv.DictReader(f))
        assert len(set(r['seed'] for r in rs))==8 and all(int(r['seed']) not in seeds for r in rs)
        seeds.update(int(r['seed']) for r in rs)
        tt=np.array([[float(r[k]) for k in ['input_ms','cpu_ms','action_ms']] for r in rs])
        assert np.all(tt[:,2]+1e-6>=tt[:,0]+tt[:,1]) and np.all(tt>0)
        timing[name]=(np.median(tt[:,1]),np.median(tt[:,2]),np.percentile(tt[:,2],95),int((tt[:,2]>20).sum()),len(tt))
    assert len({v['weights'] for v in train.values()})==len(names)
    text=['# CS5478  |  V119 时序层数、宽度和视觉细节对照','',
          '每组从冻结 V119 独立续训 4 轮。由于旧初始化权重已清理，本实验回答在当前模型上加深是否有帮助。仅使用 MuJoCo，未做实机验证。','',
          '## 全新随机撞脱','',
          '每组各 256 次。80 克红球撞击运动中的机械臂所持圆柱。专家能稳接一秒的记录才计分。触地前主动开合夹回，连续完全脱离至少 20 毫秒，最大指垫间隙至少 1 毫米。夹回后每 2 毫秒检查，共 501 点持续双指受力且无触地。','',
          '| 模型 | 主动夹回 / 计分 | 稳接 / 计分 | 稳接率 | 95% 区间 | 未评分 | 未评分中稳接 | 所有撞脱稳接 |',
          '|---|---:|---:|---:|---|---:|---:|---:|']
    for k,l in zip(names,labels):
        q=summary[k];n=q['eligible'];lo,hi=q['ci']
        text.append(f"| {l} | {q['active']}/{n} | {q['won']}/{n} | {q['rate']:.2%} | {lo:.2%} 至 {hi:.2%} | {q['unscored']} | {q['other_success']} | {q['won']+q['other_success']}/256 |")
    text+=['','### 对稳接率的影响','']
    comparisons=[(1,0,'4 层加深到 8 层'),(2,1,'8 层宽度从 256 加到 512'),(3,1,'8 层局部视觉从 64 网格提升到 128 网格')]
    if native:
        comparisons.extend([(4,1,'16 层 512 原生 1024 相对 8 层 256'),(4,2,'16 层 512 原生 1024 相对 8 层 512')])
    for i,j,what in comparisons:
        a,b=[summary[names[t]] for t in (i,j)]
        v,lo,hi=difference(a['won'],a['eligible'],b['won'],b['eligible'])
        text.append(f'- {what}，差值 {v:+.2f} 个百分点，95% 区间为 {lo:+.2f} 至 {hi:+.2f}。'+('区间包含零，增减方向仍不确定。' if lo<=0<=hi else '此为单次探索性比较。'))
    text+=['','各组独立随机，未复用训练集或其他组的脱手状态。置信区间采用 Wilson 和独立样本 Newcombe–Wilson，未校正多重比较。冻结 V119 的历史记录为 63/205（30.73%），另有 4 次未评分稳接。此次 4 层对照另续训过，需与冻结版区分。','',
          '## 计分失败分解','','| 模型 | 没夹到 | 接触未达标 | 主动夹回又失稳 | 其中 40 毫秒内失稳 |','|---|---:|---:|---:|---:|']
    for k,l in zip(names,labels):
        q=summary[k];s=q['counts']
        text.append(f"| {l} | {s.get('miss',0)} | {s.get('invalid',0)} | {s.get('lost',0)} | {q['lost40']} |")
    text+=['','### 按原动作重放','','| 模型 | 主动夹回时横向偏差中位数 | 角度偏差中位数 | 多次合爪后稳接 / 稳接 |','|---|---:|---:|---:|']
    for k,l in zip(names,labels):
        v=summary[k]
        text.append(f"| {l} | {v['radial']:.2f} mm | {v['angle']:.2f}° | {v['retry']} / {v['won']} |")
    text+=['',f"在原评测机器上按动作重放全部 {sum(q['eligible'] for q in summary.values())} 条计分轨迹和 {sum(q['other_success'] for q in summary.values())} 条独立稳接。另在远程机尝试重建对照组时发现脱手状态哈希不同，已停止跨机复核。未确认差异来源。重放不重复计分。",'','## 训练和推理','','| 模型 | 参数量 | 选中轮次 | 验证动作损失 | 合爪同步 / 705 | 再开同步 / 212 |','|---|---:|---:|---:|---:|---:|']
    for k,l in zip(names,labels):
        v=train[k];h=v['history'][v['best']]
        text.append(f"| {l} | {v['parameters']:,} | {v['best']} | {h['action']:.6f} | {h['close']} | {h['reopen']} |")
    text+=['','每组使用相同的 10,000 条训练轨迹和 500 条内部验证轨迹，共 156,916 / 7,774 个窗口。选取验证动作损失最低的训练轮次。新增 4 个残差块以恒等映射初始化，宽模型复制通道并分摊输出权重。各组独立导出一个 catch.pt。','',
          '画面保持 8 帧 256×256。高清组全景定位保留 64×64，局部从 128×128 采样 24×24，卷积后降采样。由同一原视频与控制时刻恢复高分辨率输入。追抓帧回算后与原缓存一致。保持阶段重放与旧渲染存在微小像素差异，细节分支使用原 64 网格均值加新渲染的细节，保留原低频信息。未改动原始视频。','',
          '## 20 毫秒控制预算','','| 模型 | CPU 推理中位数 | 取图到动作中位数 | 取图到动作 P95 | 超过 20 毫秒 | RTX 5070 推理中位数 / P95 |','|---|---:|---:|---:|---:|---:|']
    for k,l in zip(names,labels):
        p,med,p95,miss,n=timing[k];g=gpus[k]
        text.append(f"| {l} | {p:.2f} | {med:.2f} | {p95:.2f} | {miss}/{n} | {g['median']:.2f} / {g['p95']:.2f} |")
    text+=['','耗时单位为毫秒。每组本机 CPU 单线程预热后，另抽 8 次随机撞脱计时，含渲染、同步状态和滚动窗口，不含物理步进。远程 GPU 在同一真实校准输入上预热 25 次、测量 150 次，包含传输，不含取图。闭环试验未注入墙钟延迟。','',
          '## 本地复核','','[逐次记录](trials120.csv) · [专项回归](test120.log) · [GPU 实测](gpu120.txt)','']
    evidence=text[-4:]
    text=text[:-4]+['### RTX 5070 远程机完整耗时','','每组独立抽 8 次新撞脱，不参与计分。含单帧渲染、状态计算、8 帧窗口整理、主机与显卡间传输及模型推理。与本机 CPU 使用不同机器和随机轨迹。','','| 网络 | 决策数 | 中位数 (ms) | P95 (ms) | 最大值 (ms) | 超 20 ms 次数 |','|---|---:|---:|---:|---:|---:|']
    for k,l in zip(['temporal119']+names,['冻结 V119']+labels):
        file=out/(k+'-gpu-timing.csv')
        with file.open() as f:rows=list(csv.DictReader(f))
        new_seeds={int(row['seed']) for row in rows}
        assert len(new_seeds)==8 and not new_seeds.intersection(seeds)
        seeds.update(new_seeds)
        v=np.array([[float(r[col]) for col in ('input_ms','gpu_ms','action_ms')] for r in rows])
        assert np.all(v>0) and np.all(v[:,0]+v[:,1]<=v[:,2]+1e-6)
        tt=v[:,2]
        text.append(f'| [{l}]({file.name}) | {len(tt)} | {np.median(tt):.2f} | {np.percentile(tt,95):.2f} | {max(tt):.2f} | {(tt>20).sum()} |')
    if native:
        v=train['native16'];q=summary['native16']
        data_log=(out/'data123.log').read_bytes()
        if data_log.startswith(b'\xff\xfe'):
            data_log=data_log.decode('utf-16')
        else:
            data_log=data_log.decode('utf-8-sig')
        assert all(k in data_log for k in (SHA,expected,'verified 420 original video/control shards','verified complete dataset archive + all parts'))
        assert (v['source_rgb'],v['width'],v['layers'],v['heads'],v['tile'],v['cached_frames'])==(1024,512,16,8,96,238190)
        assert v['grad']['native']>0 and v['grad']['vision']>0
        text[0]='# CS5478  |  16 层 × 512 与 1024×1024 全臂画面'
        text[2:3]=[
             f"在 256 次独立随机撞脱中，专家稳接 {q['eligible']} 次。新模型在这些记录里主动夹回 {q['active']} 次，稳住一秒 {q['won']} 次（{q['rate']:.2%}）。另外有 {q['other_success']} 次模型独立稳接，单列统计。",
             '',f"RTX 5070 从单帧渲染到输出动作的 P95 为 {np.percentile(tt,95):.2f} 毫秒，{len(tt)} 次决策中有 {int((tt>20).sum())} 次超过 20 毫秒。仿真在推理时暂停，不能用成功率推断实机延迟表现。",
             '','每组从冻结 V119 独立续训 4 轮。表中乘号右侧是时序层宽度。最后一组同时改动层数、画面分辨率和细节提取方式，差值只反映组合效果。']
        text+=['','### 保留相同权重，调整传图时机','',
            '以下各组分别在 RTX 5070 上抽取新轨迹做计时，无重复计分。预传组在撞击前已持续取图，每帧拍到即上传。其前 7 帧的传输发生在对应采集周期，未计入脱手后第一步。每轮用真实校准画面核对 17 个滑动窗口，完整传输和复用显存的画面及动作完全一致。','',
            '| 1024 输入 | 首步超时 / 次数 | 首步最大 (ms) | 全部中位数 (ms) | 全部 P95 (ms) | 超时 / 决策 |',
            '|---|---:|---:|---:|---:|---:|']
        for suffix,title,ndraws in [('gpu-timing','每步传 8 帧',8),('stream','首步传 8 帧，随后只传新帧',8),('preload','提前逐帧上传，始终只传新帧',16)]:
            file=out/f'native16-{suffix}.csv'
            with file.open() as f: rows=list(csv.DictReader(f))
            ids={int(r['seed']) for r in rows}
            assert len(ids)==ndraws
            if suffix!='gpu-timing':
                assert ids.isdisjoint(seeds)
                seeds.update(ids)
            for seed in ids:
                ticks=[int(r['tick']) for r in rows if int(r['seed'])==seed]
                assert ticks==list(range(len(ticks)))
            assert all(float(r['input_ms'])+float(r['gpu_ms'])<=float(r['action_ms'])+1e-6 for r in rows)
            first=np.array([float(r['action_ms']) for r in rows if int(r['tick'])==0])
            all_ms=np.array([float(r['action_ms']) for r in rows])
            text.append(f'| [{title}]({file.name}) | {(first>20).sum()}/{len(first)} | {first.max():.2f} | {np.median(all_ms):.2f} | {np.percentile(all_ms,95):.2f} | {(all_ms>20).sum()}/{len(all_ms)} |')
        text[4:4]=[f"主动夹回后失稳的 {q['counts']['lost']} 次中，{q['lost40']} 次在前 40 毫秒内已失稳，{q['lost100']} 次发生在前 100 毫秒内。应优先检查合爪时机、夹持姿态和最初几步的跟随动作。",'']
        text[6]+=(f' 提前逐帧上传后，P95 为 {np.percentile(all_ms,95):.2f} 毫秒，{len(all_ms)} 次决策中有 {int((all_ms>20).sum())} 次超过 20 毫秒。16 次首步耗时最长 {first.max():.2f} 毫秒。')
        text=[s.replace('新增 4 个残差块','各模型新增的残差块').replace('画面保持 8 帧','前四组画面保持 8 帧').replace('高清组全景','第 4 组全景').replace('在同一真实校准输入上','在各自规格的固定真实校准输入上') for s in text]
        i=text.index('## 20 毫秒控制预算')
        text[i:i]=['### 原始数据和 1024 输入','',
            '沿用原轨迹编号、动作标签和训练／验证划分。按原仿真状态重新渲染 238,190 帧，原视频、控制表和 V119 保留。逐批核对轨迹编号、机器人观测、命令与缓存校验值。训练缓存只保存与推理等价的全景均值和局部原像素，可查看[相机原图](CS5478-native1024.png)。','',
            '推理只加载一个 catch.pt。输入是 8 帧间隔 20 毫秒的 1024×1024 RGB、同步的 8×54 维机器人观测及当前步号。全景按 16×16 像素求均值形成 64×64 网格，通过机器人自身位姿和相机标定保留夹爪附近 96×96 原始像素。16 层因果 Transformer 处理 8 个时刻。输出为平移 3 维、旋转 3 维、夹爪开合 1 维。模型不读取圆柱真值。','',
            f"训练耗时 {v['seconds']:.1f} 秒，PyTorch 峰值分配 {v['gpu_MB']:,} MiB。总损失为平移和旋转的平滑 L1、夹爪开合损失及 0.25 倍对准辅助损失之和。选轮只看前两项。辅助头不导出。",'',
            '各组沿用相同的保持控制。双指接触后网络继续决策 10 步，随后由原控制器保持位置，整个一秒持续检查接触。','',
            '| 轮次 | 验证动作损失 | 合爪同步 / 705 | 再开同步 / 212 | 合爪时横向偏差估计误差 (mm) |',
            '|---|---:|---:|---:|---:|',
            *[f"| {h['epoch'] or '续训前'} | {h['action']:.6f} | {h['close']} | {h['reopen']} | {h['at_close_mm']:.2f} |" for h in v['history']],
            '','这里的毫米数衡量辅助头对偏差的估计精度。物理仿真中实际夹回时的偏差见上文动作重放表。','']
        evidence[2]=f'[逐次记录]({table}) · [原数据校验](data123.log) · [专项回归](tests123.log) · [此前四组 GPU 实测](gpu120.txt) · [16 层 GPU 实测](gpu123.txt)'
        evidence+=['复查已有记录可运行以下命令，不会创建新的计分试验。','',
            '```powershell',
            r'.\.venv\Scripts\python.exe -I scripts/predict123.py results/heavy61_delivery/native16/catch.pt results/heavy61_delivery/native123/example.npz',
            r'.\.venv\Scripts\python.exe scripts/accept120.py results/heavy61_delivery/native16 --verify',
            r'.\.venv\Scripts\python.exe -m pytest tests/test_native123.py tests/test_depth120.py tests/test_temporal119.py tests/test_black119.py -q',
            r'.\.venv\Scripts\python.exe scripts/report120.py --native','```','']
    text+=['']+evidence
    for k in names:
        p='../results/heavy61_delivery/'+k+'/'
        text.append(f"- {k}　[训练]({p}fit.json) · [计分]({p}checked.json) · [耗时]({p}timing.csv) · [权重]({p}catch.pt)")
    with (out/table).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f);w.writerow('模型 编号 是否计分 主动夹回 稳接一秒 完全脱离毫秒 最大间隙毫米 首次失稳毫秒 脱手状态哈希'.split());w.writerows(trials)
    filename='CS5478-16x512-1024.md' if native else 'CS5478-depth120.md'
    (out/filename).write_text('\n'.join(text)+'\n',encoding='utf-8')
if __name__=='__main__':collect(Path('results/heavy61_delivery'),Path('output'),'--native' in sys.argv)
