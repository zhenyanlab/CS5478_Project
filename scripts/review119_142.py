"""Build the V119–V142 archive review. No training or fresh simulation."""
import csv,hashlib,json,math,re,shutil,subprocess
from pathlib import Path
from html import escape
from statistics import median
import markdown
from playwright.sync_api import sync_playwright
from pypdf import PdfReader

D=Path('results/heavy61_delivery')
O=Path('output')
DEST=O/'pdf'
TMP=Path('tmp/pdfs/versions119-142')
BASE='CS5478-V119-V142-review'
DEST.mkdir(exist_ok=True,parents=True)
TMP.mkdir(exist_ok=True,parents=True)
def read(p):return json.loads(p.read_bytes())
def sha(p):
    with p.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()
def wilson(w,n):
    p=w/n;z=1.959964
    mid=p+z*z/(2*n);span=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))
    return [(mid+s)/(1+z*z/n) for s in (-span,span)]
def difference(a,b):
    p,q=a['rate'],b['rate']
    l,h=wilson(a['w'],a['n']);u,v=wilson(b['w'],b['n'])
    return (p-q,p-q-math.hypot(p-l,v-q),p-q+math.hypot(h-p,q-u))
GROUPS=[
 ('119','temporal119','冻结基线'),('119黑图','temporal119/black-screen','全黑画面'),
 ('120对照','control120','4 层续训'),('120','depth120','8 层'),('121','wide121','8 层加宽'),
 ('122','vision122','局部高清'),('123','native16','16 层与 1024 图像'),
 ('124','pos124','位置损失'),('125','speed125','位置、速度'),('126','angle126','再加角度'),
 ('127','reinforce127','单分支 PPO'),('128','branch128','八分支 PPO'),('129','focus129','优先练漏抓'),
 ('130','step130','单步探索'),('132','multi132','多任务监督'),('133','sequence133','连续动作'),
 ('134','lead134','提前预测合爪'),('135','choice135','比较开合选择'),('137','scratch137','从零分阶段训练'),
 ('138','joint138','接触过程'),('139','track139','提前转腕'),('140','repair140','专家纠偏'),
 ('141','simple141','两项损失微调'),('142','scratch142','两项损失从零训练')]
stats={};rows=[];seeds=set();states=set();hashes=set()
for code,folder,label in GROUPS:
    p=D/folder
    data=read(p/'results.json');raw=data['rows'];s=data['summary']
    root=p if code!='119黑图' else p.parent
    weight=sha(root/'catch.pt')
    assert data['model']==weight==read(root/'fit.json')['weights'],code
    hashes.add(weight)
    assert len(raw)==s['n']==(512 if code.startswith('119') else 256)
    for i,r in enumerate(raw):
        assert r['index']==i and r['seed'] not in seeds and r['state_sha'] not in states
        assert r['strike']['ball_mass_kg']==.08 and r['hit']['tick']<r['release']
        seeds.add(r['seed']);states.add(r['state_sha'])
    keep=[r['model'] for r in raw if r['eligible']]
    n=len(keep);a=sum(m['active'] for m in keep);w=sum(m['stable'] for m in keep)
    miss=sum(not m['caught'] for m in keep);invalid=sum(m['caught'] and not m['active'] for m in keep)
    ground=sum(m['active'] and m['ground'] for m in keep)
    extra=sum(not r['eligible'] and r['model']['stable'] for r in raw)
    assert n==s['eligible'] and n==miss+invalid+a and w==s['won'] and extra==s['other_success']
    assert len(raw)-n==s['unscored'] and abs(w/n-s['rate'])<1e-10
    good=add=None
    retry=None
    if code.isnumeric() and int(code)>=137:
        retry=O/('mt'+code)/('failures/retry.json' if code=='137' else 'retry.json')
        audit=read(retry)
        assert [v['index'] for v in audit]==[r['index'] for r in raw if r['eligible'] and r['model']['caught'] and not r['model']['active']]
        later=[r['found'] for r in audit if r['found']]
        assert all(m['active'] and m['gap']>=1 and m['free_ms']>=20 for m in later)
        good=len(later);add=sum(m['stable'] for m in later)
    l,h=wilson(w,n)
    stats[code]=dict(n=n,a=a,w=w,rate=w/n,good=good,add=add,extra=extra,off=len(raw)-n,label=label,l=l,h=h)
    rows.append(['V'+code,label,len(raw),n,miss,invalid,a,ground,a-w-ground,w,f'{w/n:.2%}',f'{l:.2%}',f'{h:.2%}',len(raw)-n,extra,
        good,add,'' if add is None else w+add,'' if add is None else f'{(w+add)/n:.2%}',weight,(p/'results.json').as_posix(),retry.as_posix() if retry else ''])
assert len(states)==len(seeds)==6656 and len(hashes)==23 and sum(r[3] for r in rows)==2723
assert sum(r[3] for r in rows)+sum(r[13] for r in rows)==6656
with (DEST/(BASE+'.csv')).open('w',newline='',encoding='utf-8-sig') as f:
    out=csv.writer(f)
    out.writerow('版本 实验 全部撞脱 专家有解 漏抓 首触未达标 原有效夹回 夹回后触地 失力未触地 原稳接 原稳接率 Wilson下限 Wilson上限 未评分 未评分中原稳接 后续有效夹回 后续新增稳接 计入补抓稳接 计入补抓稳接率 权重SHA256 原统计来源 补抓来源'.split())
    out.writerows(rows)
print('verified',len(rows),len(states),len(hashes),difference(stats['128'],stats['119']))
def table(header,items):
    def line(seq):return '| '+' | '.join(map(str,seq))+' |'
    return '\n'.join([line(header),line(['---']+['---:']*(len(header)-1)),*map(line,items)])
def brief(keys):
    return table(['实验','有效夹回','稳接 / 计分','稳接率','95% 区间'],[[f"V{k}　{q['label']}",q['a'],f"{q['w']} / {q['n']}",f"{q['rate']:.2%}",f"{q['l']:.1%} – {q['h']:.1%}"] for k in keys for q in [stats[k]]])
def retry_table():
    return table(['版本','原稳接 / 计分','补抓夹回','其中稳接','合计稳接 / 计分','复核稳接率'],
        [[f'V{k}',f"{q['w']} / {q['n']}",q['good'],f"+{q['add']}",f"{q['w']+q['add']} / {q['n']}",f"{(q['w']+q['add'])/q['n']:.2%}"] for k,q in stats.items() if q['good'] is not None])
def full_table():
    return table(['版本','试验内容','撞脱','计分','夹回','稳接','稳接率','未评分','独立稳接'],[[r[i] for i in [0,1,2,3,6,9,10,13,14]] for r in rows])
def chart():
    bits=[]
    for key in ['119','119黑图','120','123','128','133','139','142']:
        q=stats[key]; pos=q['rate']*200
        bits.append(f"""<div class="point"><span>V{key}　{q['label']}</span>
        <div class="track"><i style="left:{q['l']*200}%;width:{(q['h']-q['l'])*200}%"></i><b style="left:{pos}%"></b></div>
        <strong>{q['rate']:.2%}</strong></div>""")
    return '<div class="chart">'+''.join(bits)+'<div class="axis"><span>0</span><span>10</span><span>20</span><span>30</span><span>40</span><span>50%</span></div></div>'
pages=[]
def page(topic,title,body,sources):
    for name,p in sources:
        assert (DEST/p).is_file(),p
    pages.append((topic,title,body.strip(),sources))
def refs(*names):
    return [('V'+s[2:],f'../{s}/results.md') for s in names]
orig=('V119 测试报告','CS5478-V119-test-report.md')
large=('层数与视觉','../CS5478-16x512-1024.md')
loss=('损失对照','../loss124/results.md')
delta,low,high=difference(stats['128'],stats['119'])

page('01   /   结论','机械臂空中重抓测试回顾',f"""
**V119 至 V142　·　MuJoCo 仿真　·　2026 年 12 月 16 日**

我们测试了画面、模型大小、训练数据、合爪时机、夹持姿态和训练方法。最明确的结果是，去掉画面会大幅降低稳接率。扩大网络或增加训练目标，至今没有带来可确认的稳定提升。

@NUMBERS@

## 哪些版本接得更稳

@CHART@

横线表示单组稳接率的 95% 置信区间，圆点表示实测比例。图中沿用各版原始评分，首次双指接触未达标后的补抓不计入图中。第 7 页单列补抓复核，第 8 页列出全部实验。

## 三个判断

**画面提供了重要信息。** V119 正常画面稳接 63/205，黑图仅 9/222，下降 26.68 个百分点。黑图仍保留机器人观测和接触信号。

**最高单轮成绩是 V128。** 八分支强化学习稳接 37/111，比 V119 高 {delta*100:.2f} 个百分点。差值的 95% 区间为 {low*100:+.2f} 至 {high*100:+.2f} 个百分点，仍包含零。

**从零训练没有拉开差距。** 计入后续补抓，V141 微调为 22/93（23.66%），V142 从零训练为 25/106（23.58%）。两版的训练数据和轮数也变了，无法把差异单独归因于初始化。
""",[orig,*refs('rl128','mt142')])
page('02   /   V119','画面能帮机械臂接住多少次',"""
@IMAGE@

## V119 的正常画面与全黑画面对照

两组使用同一份冻结权重，各自随机撞脱 512 次。黑图组只替换画面，机器人状态、控制历史和接触信息继续提供。两组的撞脱事件不同。

| 结果 | 正常画面 | 全黑画面 |
|---|---:|---:|
| 专家能稳接，纳入评分 | 205 | 222 |
| 触地前有效夹回 | 136 | 43 |
| 稳满一秒 | 63 / 205 | 9 / 222 |
| 稳接率 | 30.73% | 4.05% |
| 已夹回后稳住的比例 | 46.32% | 20.93% |
| 首步沿夹爪局部 Y 轴与专家同向 | 72.20% | 66.22% |

黑图组 512 次首步的局部 Y 分量全部为负。计分记录中，专家恰好也选负向的有 147/222。固定方向偏好和保留的状态信息都可能帮助模型偶尔接住，现有试验无法分别量化它们的作用。

## 多次尝试与连续演示

正常画面的 63 次稳接中，27 次在夹回前发出至少两次合爪指令。第 40 号在脱手后 20 和 60 毫秒先后合爪，78 毫秒时夹回。另做了连续三轮演示，每轮都通过 501 点检查，演示没有重复计分。

> 评分用的分母是专家能主动夹回并稳住一秒的撞脱数。专家没找到解的记录单列，其中模型自己稳接的次数也单列。专家只用于评估，推理不读取圆柱真值和未来画面。
""",[orig,('V119 原理','CS5478-V119-principles-and-tests.md'),('逐条结果','CS5478-V119-trials.csv')])
page('03   /   V120 — V126','加深网络、放大画面和调整损失',f"""
## 先把深度、宽度和局部画面拆开比较

各组从 V119 出发，分别续训 4 轮，使用相同的 10,000 条训练和 500 条验证示范。V120 四层组也做了续训，应和冻结版 V119 分开看。

{brief(['120对照','120','121','122','123'])}

V120 把时序模块从 4 层加到 8 层，宽度维持 256。相对四层续训对照，差值为 +9.95 个百分点，95% 区间为 −1.81 至 +21.46。V121 把 8 层网络加宽到 512，V122 保持 8 层、宽度 256，改用更细的局部图像。后两者都没超过 V120 八层组。

**V123 同时改变了网络和图像。** 16 层、宽度 512，参数量从 V119 的 248 万增至 3,415 万。按原仿真状态重新渲染 238,190 帧 1024×1024 图像。模型将全景压为 64×64，同时保留夹爪附近 96×96 原像素。无法单独判断分辨率的贡献。

## 20 毫秒内来得及发指令吗

| V123 在 RTX 5070 上的图像传输方式 | 中位数 | P95 | 超过 20 ms |
|---|---:|---:|---:|
| 每步传输完整 8 帧 | 17.52 ms | 20.42 ms | 12 / 123 |
| 首步传 8 帧，此后只传新帧 | 12.32 ms | 19.00 ms | 3 / 110 |
| 撞击前就逐帧上传 | 12.42 ms | 14.99 ms | 0 / 238 |

以上测量从取图到发令。闭环仿真在推理时暂停物理时钟，因此这些测试无法判断实机延迟会造成多少漏抓。

## 在损失中加入接触约束

三组均从 V119 出发，用 V123 的结构，在 31,378 个接触前窗口上逐项增加惩罚。

{brief(['124','125','126'])}

三组稳接率均低于 V123 的 28.10%。局部动作近似没有完整模拟夹爪接触对圆柱的反作用。
""",[('深度对照','../CS5478-depth120.md'),large,loss])
page('04   /   V127 — V131','用稳接结果训练，再核对数据',f"""
## 四次 PPO 强化学习试验

每条训练分支只有在空中主动夹回、双指连续受力一秒且不触地时才得 1 分，其他情况得 0 分。训练时允许探索，同一次脱手的多个分支共用起点。正式测试重新随机生成，关闭探索。

{brief(['127','128','129','130'])}

**V127　每个起点试一次。** 从 V123 出发，用 1,024 条训练记录做闭环探索。共执行 15,612 次决策，374 条训练轨迹获得终局奖励。

**V128　同一起点试八次。** 从 V123 重新出发，1,250 个起点共 10,000 次尝试，835 组有成有败。每条分支与另外七条的平均分比较。视觉、时序和动作网络一同更新。相对 V127 提高 7.86 个百分点，差值区间仍跨零。

**V129　优先练漏抓和无效接触。** 从 V128 出发，另用 500 个起点各试八次。整条轨迹共用一个反馈值，难以识别哪一步最关键。

**V130　只给一个决策反馈。** 也从 V128 出发，在实际执行过的一个时刻改变动作，随后按新画面继续追抓。500 个起点共 4,000 个分支，132 组出现不同成败结果。两次改动都没超过 V128。

## V131　训练数据和画面是否对得上

| 检查 | 结果 |
|---|---|
| 控制表和物理轨迹重放 | 本机 4,200 条、远程机 6,300 条，控制、机器人观测和物理标签通过核对 |
| 图像缓存和时间同步 | 核对 420 批校验值，每批抽一条重渲染 8 帧，3,360 帧都与正确时刻最接近 |
| 像素差异 | 渲染预热后 3,053 帧完全一致，其余帧单个通道最大差 1/255。另查冷启动首帧，最大差 5/255 |
| 未来预测标签 | 向前看 20、40、60 ms 时，目标已到或越过夹回时刻的比例为 17.57%、35.14%、52.51% |

**处理方式。** 保留专家动作和完整轨迹，后续只对夹回前仍有效的运动目标计算预测误差。此次采用图像抽查，未逐像素重解码全部视频。V131 没有新模型成绩。
""",[*refs('rl127','rl128','rl129','rl130'),('V131 数据复核','../audit131/results.md')])

page('05   /   V132 — V136','预测更准，是否就能接得更稳',f"""
V132 至 V135 分别从 V128 权重开始，使用完整训练集，各训练 4 轮。辅助预测用于训练和离线检查。推理仍然每 20 毫秒只输出当前一步动作。

{brief(['132','133','134','135'])}

## V132　预测圆柱在哪里、往哪走

训练时增加 27 个辅助输出。当前中心、轴向和相对速度占 9 维，未来 20、40、60 毫秒的中心和轴向占 18 维。排除已到夹回时刻的未来预测目标。

用相同方法从模型内部特征估算物体状态。合爪时中心误差从 V128 的 5.58 mm 降至 4.78 mm，轴向误差从 11.43° 降到 8.51°。闭环稳接率却从 33.33% 变为 30.19%。这些读数还包含离线估算方法自身的误差。

## V133　让模型学习一段连续动作

将平移与转动分开归一化。运动损失的 65% 来自单步动作，35% 来自夹回前后连续多步的累计指令误差，让连续朝同一方向偏离的代价更高。网络仍逐步看图、纠正动作。

训练集有 3,863/10,000 条在脱手后 20 毫秒首次合爪，4,382 条有多次尝试。最后一次发出合爪指令到真正夹住的间隔中位数为 36 毫秒。判断何时发令必须考虑闭合过程。

## V134 与 V135　比较不同的合爪选择

**V134** 保持专家的平移和转动指令，分别等 20、40、60 毫秒再闭合，训练模型预判哪个时刻能稳接。500 条验证记录中，有 103 条在脱手后等 20 毫秒闭合能成功。该测试没有给策略设置固定等待时长。

**V135** 在 24,193 个只有开或合一种选择成功的训练窗口中增加开合监督。内部验证中选对的次数从 806/1,140 增至 949/1,140，但闭环漏抓从 9/99 增至 28/100。

> V136 试验调整开合样本权重，并加强合爪附近的速度监督。仅确认 88 条训练和 12 条验证的试跑。完整训练日志中途结束，未找到正式权重和闭环成绩。
""",[*refs('mt132','mt133','mt134','mt135'),('时机诊断','../mt133/timing20.md'),('V136 试跑','../mt136/pilot.json')])
page('06   /   V137 — V139','夹回后为什么又掉了',f"""
## 三版均从随机参数开始

**V137** 先学习视觉定位和相对运动，再联合训练。预训练期间，内部验证的三维相对位置平均误差从 23.99 mm 降到 9.49 mm，相对速度误差从 0.392 m/s 降到 0.236 m/s。

**V138** 增加接触前最多三步的时间、位置、速度和角度监督。**V139** 把观察范围延长至接触前 100 毫秒，学习提前转腕，并在最后 40 毫秒跟踪每步平移。

{brief(['137','138','139'])}

## V137 的四类离线重放

103 次计分撞脱中，16 次漏抓，27 次首次接触无效，60 次有效夹回。后者有 23 次稳接、23 次触地、14 次短暂失力后恢复。以下检查重放已有动作，不计入新模型成绩。

| 诊断问题 | 操作与结果 |
|---|---|
| 夹持力度不足吗 | 对 60 次有效夹回，夹回后持续发夹紧指令仍稳接 23 次。改为保持位置或保持位置并夹紧，均为 19 次。未改变电机最大夹力。 |
| 哪些动作需要配合 | 对 103 次计分记录，用专家指令分别替换平移、旋转、开合，稳接 20、24、12 次。一起替换平移和开合为 37 次，原模型为 23 次。 |
| 提前改角度有用吗 | 合爪前对位置、速度和夹角做 360 次单项调整重放，未超过原结果。提前转腕的四种方案稳接 17 至 22 次，原来为 23/60。 |
| 失稳能提前看出吗 | 合爪前 20 ms，稳接与未稳接的角度偏差中位数为 1.56° 和 7.48°。夹回后触地的记录在接触时横向偏差达 18.39 mm，未触地组为 5.41 mm。 |

## V139 与同次撞脱的专家对照

早在 V123，稳接组接触时的横向偏差中位数为 5.99 mm，触地组为 16.99 mm。V139 夹回后触地的 27 条中，有 25 条在双指接触时比专家更偏离圆柱轴线，17 条角度偏差更大，20 条相对速度更高。这些情况会重叠。位置、角度与时机需要一起观察，单独改变一个量无法解释全部失败。
""",[*refs('mt137','mt138','mt139'),('指令替换','../mt137/failures/report.md'),('夹持复核','../mt137/hold/report.md'),('合爪前调整','../mt137/preclose/report.md'),('V123 诊断','../native16-contact/diagnosis.md')])
page('07   /   V140 — V142','专家纠偏、简化损失与从零训练',f"""
## 三种训练做法

**V140　专家接手纠偏。** 从训练分区抽 500 条，重放 V139 的前 1 至 4 步。得到 139 条成功纠偏示范，排除接手前 309 条模型指令的模仿损失。加入 1,800 条原专家示范，从 V139 开始微调 4 轮。

**V141　只学运动和开合。** 沿用相同的 V139 起始权重、1,939 条记录和训练计划。去掉接触误差、提前转腕、位置跟踪和联合对准四项额外惩罚，保留六维动作的 Smooth L1 和夹爪开合的二分类交叉熵。

**V142　全网络从零开始。** 使用同样的两项损失，随机初始化，不加载任何旧权重，不单独预训练视觉。使用完整 10,000 条示范训练 12 轮，按 500 条内部验证数据选择第 10 轮，验证损失从 0.9057 降到 0.3413。

## 首次接触无效后，补抓能挽回多少次

旧评测在首次双指受力时判定。下表重放首次接触未达标后的原控制序列，从第一次符合条件的主动夹回开始检查一秒。已有效夹回又失力的记录仍算失败。没有产生新测试样本。

{retry_table()}

**V141 与 V142 的差别。** 计入补抓，有效夹回从 66/93 变为 55/106，夹回后稳满一秒的比例从 33.33% 变为 45.45%。最终稳接率只相差 −0.07 个百分点，差值的 95% 区间为 −11.97 至 +11.57 个百分点。

**最新部署检查。** V142 另在 150 次未评分记录中独立稳接 4 次。单份权重独立进程推理通过。RTX 5070 预传图像的 226 次决策，中位数 12.33 ms，P95 为 14.46 ms，无超时。验证画面置黑后损失升至 0.4117，这项离线检查没有测黑图稳接率。该版回归测试 105 项通过。
""",[*refs('mt140','mt141','mt142'),('回归日志','../mt142/tests.log')])
page('08   /   附表','24 组正式闭环结果',f"""
各行使用存档原始评分，保持首次双指受力的判定。夹回、稳接均只统计专家有解的记录，稳接率为稳接数除以计分数。右列为未评分记录中模型独立稳接的次数。

{full_table()}

**复核范围。** 24 组共 6,656 次撞脱，2,723 次计分，3,933 次未评分。核对了原始逐条记录、随机种子、脱手状态哈希和 23 份模型权重校验值。V119 黑图复用同一权重。V131 为诊断，V136 仅有试跑，均不列入此表。

**比较限制。** 每组随机输入独立。单组区间使用 Wilson 方法，差值采用 Newcombe–Wilson 方法，未做多重比较校正。没有实机接球或通信延迟实测。分支训练、计时、离线重放和视频演示均未计入 6,656 次。
""",[('逐版核验表',BASE+'.csv')])

image_url='../CS5478-native1024.png'
assert (DEST/image_url).exists()
intro="""机械臂移动中保持夹紧，由 80 克红球撞脱圆柱。要求圆柱连续完全脱离机器人至少 20 毫秒，最大指垫间隙至少 1 毫米。触地前主动重新夹回，之后每 2 毫秒核对一次双指受力和触地情况，连续 501 点通过才算稳接。

V119 用 4 层、宽度 256 的 Transformer 融合 8 帧 256×256 全臂图像、同步的 8×54 维机器人观测和步号。每 20 毫秒决策一次，输出 3 维平移、3 维旋转和 1 个开合指令。首次双指接触后模型再控制 10 步，随后由位置控制器保持。"""
numbers="""24 组正式评估，6,656 次独立随机撞脱，2,723 次专家有解。"""
chartmd=brief(['119','119黑图','120','123','128','133','139','142'])
def rich(s):return markdown.markdown(s,extensions=['tables'])
docs=[];parts=[]
for i,(topic,title,content,refs_) in enumerate(pages,1):
    sources=' · '.join(f'[{name}]({url})' for name,url in refs_)
    a=content.replace('@IMAGE@',intro+'\n\n![原生全臂视角，V123 起使用]('+image_url+')').replace('@NUMBERS@',numbers).replace('@CHART@',chartmd)
    a=a.replace('横线表示单组稳接率的 95% 置信区间，圆点表示实测比例。图中','表中列出单组稳接率的 95% 置信区间。各组')
    docs.append(f'# {topic}　{title}\n\n{a}\n\n资料　{sources}')
    content=rich(content).replace('<p>@NUMBERS@</p>','<div class="kpis"><span>24<small>正式测试组</small></span><span>6,656<small>随机撞脱次数</small></span><span>2,723<small>专家有解次数</small></span></div>').replace('<p>@CHART@</p>',chart())
    content=content.replace('<p>@IMAGE@</p>',f'<div class="intro"><div>{rich(intro)}</div><figure><img src="{(DEST/image_url).resolve().as_uri()}"><figcaption>全臂视角示例 · V123 原生 1024 图像</figcaption></figure></div>')
    parts.append(f"""<section id="p{i}"><header>CS5478　 / 　机械臂空中重抓 <span>V119 — V142　　实验回顾</span></header>
    <main><div class="topic">{topic}</div><h1>{title}</h1>{content}</main>
    <footer><span>资料　{'　·　'.join(name for name,_ in refs_)}</span><b>0{i}　/　08</b></footer></section>""")
(DEST/(BASE+'.md')).write_text('\n\n---\n\n'.join(docs)+'\n',encoding='utf-8-sig')
css="""
@page {size:A4;margin:0}
*{box-sizing:border-box} body{margin:0;font-family:"Microsoft YaHei",sans-serif;color:#1d3446;font-variant-numeric:tabular-nums}
section{width:210mm;height:297mm;position:relative;padding:12mm 15mm 13mm;break-after:page;background:white}
section:last-child{break-after:auto}
header,footer{display:flex;justify-content:space-between;color:#476579;font-size:12px;letter-spacing:.5px}
header{font-weight:700;border-bottom:2px solid #073852;padding-bottom:11px}
footer{position:absolute;bottom:10mm;left:15mm;right:15mm;border-top:1px solid #bbced3;padding-top:10px;font-size:11px}
footer b{color:#087568}
main{font-size:15px;line-height:1.68}
.topic{color:#087768;margin-top:23px;font-size:13px;letter-spacing:1.6px;font-weight:700}
h1{font-size:30px;color:#082f49;letter-spacing:.6px;margin:6px 0 16px;line-height:1.4}
h2{font-size:19px;color:#0c5863;line-height:1.4;margin:22px 0 10px;border-left:4px solid #e98a44;padding-left:10px}
p{margin:10px 0;text-align:justify}strong{color:#073c59}
table{border-collapse:collapse;width:100%;font-size:14px;line-height:1.52;margin:13px 0 16px}
th{color:white;background:#103c55;font-weight:500}th,td{padding:6px 10px;border-bottom:1px solid #dae6e9}
td:first-child{font-weight:700;color:#13485a}
tbody tr:nth-child(even){background:#f0f6f7}thead th{white-space:nowrap}
blockquote{margin:17px 0 0;background:#ebf6f4;padding:11px 15px;border-left:3px solid #008675;color:#214955}blockquote p{margin:0}
#p1 h1{font-size:36px;margin-bottom:7px}#p1 main>p:first-of-type strong{font-size:14px;color:#627a87}
.kpis{display:flex;background:#0b344e;color:#fff;padding:17px 0;margin:17px 0 20px}
.kpis span{width:33.33%;text-align:center;font-size:29px;font-weight:700;line-height:1.2}
.kpis span+span{border-left:1px solid #698494}.kpis small{display:block;font-size:13px;font-weight:400;color:#c6ede7;margin-top:5px}
.chart{padding:4px 0 8px}.point{display:grid;grid-template-columns:202px 1fr 78px;align-items:center;font-size:13px;height:27px}
.point strong{text-align:right}.track{height:27px;position:relative;background:linear-gradient(to right,#d8e4e9 1px,transparent 1px) 0 0/20% 100%;border-right:1px solid #d8e4e9}
.track i,.track b{position:absolute;display:block;top:50%;background:#83bbb7;transform:translateY(-50%);height:4px;border-radius:4px}
.track b{width:10px;height:10px;background:#006c68;transform:translate(-50%,-50%);border-radius:50%}
.point:nth-child(2) .track b{background:#c86821}.point:nth-child(2) .track i{background:#edb17d}
.axis{margin:4px 66px 0 199px;display:flex;justify-content:space-between;font-size:11px;color:#607987}
#p1 .chart+p{font-size:13px;color:#536974}
.intro{display:grid;grid-template-columns:1fr 231px;gap:19px;align-items:center}
figure{margin:0}figure img{display:block;width:100%;border-radius:3px}figcaption{text-align:center;font-size:12px;color:#627985;padding-top:4px}
#p4 table:last-of-type td,#p6 table:last-of-type td{text-align:left!important}#p4 table:last-of-type th,#p6 table:last-of-type th{text-align:left!important}
#p4 table:last-of-type td:first-child,#p6 table:last-of-type td:first-child{width:24%}
#p8 table{font-size:13px;line-height:1.38}#p8 th,#p8 td{padding:4px 7px}
#p8 tr:nth-child(11),#p8 tr:nth-child(15),#p8 tr:nth-child(19),#p8 tr:nth-child(22){border-top:2px solid #a3bbc4}
#p8 td:nth-child(2),#p8 th:nth-child(2){text-align:left!important}#p8 td:nth-child(7){color:#006b61;font-weight:700}
#p8 p{font-size:14px}
"""
html=TMP/'review.html'
html.write_text('<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>CS5478 机械臂空中重抓测试回顾 · V119 至 V142</title><style>'+css+'</style><body>'+''.join(parts)+'</body></html>',encoding='utf8')
pdf=DEST/(BASE+'.pdf')
with sync_playwright() as pw:
    browser=pw.chromium.launch(channel='msedge',headless=True)
    tab=browser.new_page()
    tab.goto(html.resolve().as_uri())
    tab.emulate_media(media='print')
    tab.evaluate("document.fonts.ready")
    assert tab.evaluate('document.images[0].naturalWidth')==1024
    sizes=tab.evaluate("""() => Array.from(document.querySelectorAll('section'),s=>{
        const m=s.querySelector('main'),f=s.querySelector('footer')
        let gap=()=>f.getBoundingClientRect().top-m.getBoundingClientRect().bottom
        for(let j=0;j<15 && gap()<16;j++){
            m.style.fontSize=(14.9-j*.1)+'px';m.style.lineHeight=1.66-j*.022
            for(const e of m.querySelectorAll('td,th')) {e.style.paddingBlock=((s.id=='p8'?4:5.8)-j*.16)+'px';e.style.fontSize=((s.id=='p8'?13:14)-j*.075)+'px'}
            for(const e of m.querySelectorAll('h2'))e.style.marginTop=(20-j*.48)+'px'
        }
        return [s.id,Math.round(gap()),m.scrollWidth-m.clientWidth,getComputedStyle(m).fontSize]
    })""")
    print(sizes)
    assert all(gap>=12 and over<=1 for _,gap,over,size in sizes)
    tab.pdf(path=str(pdf),prefer_css_page_size=True,print_background=True,outline=True)
    browser.close()
doc=PdfReader(pdf)
assert len(doc.pages)==len(pages)
for n,(p,(_,title,_,_)) in enumerate(zip(doc.pages,pages,strict=True),1):
    t=re.sub(r'\s','',p.extract_text())
    assert re.sub(r'\s','',title) in t,(n,t[:120])
    assert '@CHART@' not in t
assert all(y in doc.pages[-1].extract_text() for y in ('33.33%','21.70%','30.73%'))
print(pdf,pdf.stat().st_size)

source=pdf.with_suffix('.md').read_text('utf-8-sig')
assert all((DEST/f).is_file() for f in re.findall(r'\]\(([^)]+)\)',source))
with pdf.with_suffix('.csv').open(encoding='utf-8-sig') as f:
    table_rows=list(csv.reader(f))
assert len(table_rows)==25 and all(len(r)==22 for r in table_rows)
last=re.sub(r'\s+','',doc.pages[-1].extract_text())
for r in table_rows[1:]:
    columns=[r[i] for i in (0,1,2,3,6,9,10,13,14)]
    line=re.sub(r'\s+','',''.join(columns))
    assert line in last and '| '+' | '.join(columns)+' |' in source, line
    assert Path(r[-2]).is_file()
    if r[-1]:assert Path(r[-1]).is_file()
print('All 24 rows consistent across PDF, CSV and Markdown.')
