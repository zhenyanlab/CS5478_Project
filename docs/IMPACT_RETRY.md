# 小球撞击与落地重试

当前入口默认沿三维椭圆连续搬运，随机时刻发球。旧静止版复现须额外指定 --stationary。此前100组静止对照不能代表运动中表现。

    python scripts/impact_retry.py results/new42 42 5
    python scripts/check_impact_replay.py results/new42 42
    python scripts/render_impact_retry.py results/new42
    python scripts/check_moving_video.py results/new42

results/moving42 的4180步动作重放通过。五次撞击瞬间末端速度为0.089至0.117米每秒，之前半秒内最低0.079米每秒。五个同状态无球分支继续运动12秒，按50Hz检查均保持双侧接触。第3次撞击后空中追赶失败，落地捡回后继续搬运。其余四次未完全脱手。视频4932帧，98.64秒。种子41另一次试验在第二次撞击后滚出范围，捡取失败。沿用原融合模型，地面捡取依赖仿真位姿。

使用原项目 launch_ball 和已有融合权重。夹爪保持闭合指令，圆柱不施加额外外力。连续无机器人接触且未触地20毫秒后才允许模型追赶。地面捡取用仿真位姿，移位和保持用规则。为避免空夹后手指穿越限位，实验调整了指关节限位响应、裕量及阻尼。未重新训练。

从项目根目录用新的输出目录复现五轮录像。

    python scripts/impact_retry.py results/new35 31 5 --speed 2 6.5 --iterations 1 --stationary
    python scripts/check_impact_replay.py results/new35 31
    python scripts/render_impact_retry.py results/new35
    python scripts/check_impact_video.py results/new35

results/impact35 共40000个物理步，4000步动作重放通过，视频4854帧。5次撞中，3次保持，2次脱手后落地并捡回。第3和5轮不发球也会落地，不能单独归因于撞击。

另一个种子32使用默认3至10米每秒。第2次撞击后圆柱滚出范围，地面捡取失败，运行中断并保存 results/impact36。用 check_impact_replay.py 传入该目录和32重放1888步，验证同状态不发球时12秒仍夹持。render_impact_pair.py 传入目录生成第二轮对照，1095帧已解码。对照每20毫秒观察一次，碰撞记录每2毫秒一次。

早期试跑 impact31 至 impact34 保留了采样中断和落地捡取失败。两段录像为选取的机制示例，不能推断总体接回率。

## 无撞击滑移诊断

运行 python scripts/diagnose_hold_slip.py results/impact35 31，在各轮发球前复制状态并保持，不发球。结果保存在 slip_*.csv。原仓库 1fe280b 已有无扰动滑移诊断脚本 experiments/legacy/demo/nominal_grasp_creep_root_cause.py。以下数值来自当前实验。

第3、5轮基线分别在4.16、8.72秒触地，单指初始法向力约9牛。夹爪执行器增益翻倍后分别在4.88、8.30秒触地。保持原夹力，仅在诊断副本中将 noslip_iterations 从1增至20，两轮均保持12秒，按20毫秒采样双侧接触力均高于8.9牛。证据指向接触求解引起的滑移对这两个姿态影响明显。尚未评估调整对真实碰撞后脱手率的影响。

## 新版求解器对照

新撞击入口默认20次，旧录像复现请指定 --iterations 1。原项目的冻结配置仍为1。两组均沿用相同手指限位和阻尼。运行以下命令时使用新的输出目录。

    python scripts/impact_stability.py results/new_solver --workers 10
    python scripts/audit_impact_stability.py results/new_solver
    python scripts/impact_teacher_trials.py results/new_solver

种子20261210。100次从地面竖直夹起，随机改变夹取高度、运输目标、等待时间及小球参数。准备阶段均用20次，随后复制同一状态，对比1次与20次、有球与无球四个分支。每2毫秒记录接触，观察12秒，触地提前终止。该对照不调用补救网络。全程双侧接触才算稳定，仅在无球稳定且有球撞中后连续脱手至少20毫秒时计为撞击脱手。编号0至69可用于专家示范探索，其余不参与专家参数选择。

2026-12-10 实测保存在 results/solver100。远端和本地逐条复核400条轨迹。无球均100/100保持，12秒相对位移中位数分别0.230和0.071毫米。小球均撞中，完全脱手并触地分别13和2次，最后100毫秒双侧夹持分别87和98次。撞击中短时接触中断不能直接算作完全脱手。未用实体测量标定求解器，不能据此证明20次更符合实物。

20次设置下只有22号和99号完全脱手。99号保留。22号从发射到旧触发约440毫秒，圆柱相对手部偏移变化约41毫米。原专家尝试0、1、2步开爪均失败。另跑 python scripts/impact_teacher_trials.py results/new_solver --early，在首个双侧接触中断的控制采样点触发，约为发射后20毫秒。0和1步避免完全脱手，2步发生脱手后接回。均保持12秒。提前动作本身可能影响是否脱手，不能将三次都算为空中接回。专家读取仿真物体真值，无法代表当前网络。仅一个独立训练场景，不足以验证泛化，尚未重训。

本地 tests/test_impact_stability.py 实际物理分支、结果篡改检测及防覆盖测试通过。下一轮应增加不同夹持姿态与撞击条件，保留无撞击和无需干预的对照，评估误触发。旧录像的 --iterations 1 参数适用于两种旧种子。

## 运动中保持夹紧的撞落测试（2026-12-10）

    python scripts/impact_retry.py results/new_stress 43 5 --stress --speed 5 15
    python scripts/check_impact_replay.py results/new_stress 43
    python scripts/render_impact_retry.py results/new_stress
    python scripts/check_moving_video.py results/new_stress
    python -m pytest tests/test_impact_evidence.py tests/test_impact_stability.py

results/stress43 保存实测。仅在 --stress 下复制当前状态，筛选真实撞落且预计落点便于重新捡取的来球。每轮候选记录在 search 文件，默认随机模式保持原样。筛选使用仿真真值，不向追赶网络提供候选信息。这组结果不能估计随机撞落概率。

5 次碰撞时均在移动。撞击前半秒双侧接触，至连续脱离至少 20 毫秒并触发追赶前，夹紧指令始终为 +1。指令不等于瞬时接触力。撞击到持续脱离分别为 26、32、214、248、36 毫秒。5 次均落地，由位姿引导重新捡起。沿用已有网络。逐控制步回放 3108 步一致，5 个无球分支各 6020 个物理步均双侧接触。验收见 replay.json 和 motion.json。视频完整解码 4088 帧。两项回归测试通过。

## 运动中撞落后的追赶微调

2026-12-10，远端 Windows RTX 5070。结果目录 results/motion_train44。复跑时使用新目录，在项目根目录依次执行下列命令。

    python scripts/moving_dataset.py results/new_motion 16 64 6 44401
    python scripts/train_moving.py results/new_motion collect
    python scripts/train_moving.py results/new_motion train
    python scripts/train_moving.py results/new_motion evaluate
    python scripts/audit_moving.py results/new_motion
    python -m pytest tests/test_moving_dataset.py tests/test_impact_evidence.py
    python scripts/impact_retry.py results/new_demo 43 5 --stress --speed 5 15 --checkpoint results/new_motion/pilot/candidate.pt

最后一条是可选演示命令，本轮测试使用 evaluate。按搬运轨迹分组，每四组留一组测试。每组从同一抓持状态分出64个来球条件，并检查无球搬运12秒。17次未命中，914次在0.5秒观察窗内未触发，不能推断之后始终夹稳。93次撞击后确认连续20毫秒脱手。8种示范控制设置均未达到接回并连续双侧夹持12秒的要求。仿真真值仅用于生成纠偏标签、评估和场景控制。新数据记录旧策略实际访问状态的前9步，每步8帧全景和局部图及同步状态。速度标签来自追赶控制器，夹爪标签保留旧策略输出。没有把失败标为成功。短状态快照直接恢复存在偏差，已改为从抓取开始重建并核对状态及触发位置。

67个训练事件产生603条新样本。与等量抽样的旧训练数据混合，从旧融合网络微调12轮，末轮另存 candidate.pt。26个测试事件来自4条未训练轨迹。旧、新、新模型黑图各0次接回，全部落地。触发起前5个控制时刻的夹取中心与圆柱中心平均距离分别为86.55、77.05、97.84毫米。该距离只反映早期追赶，不代表接回成功。尚未验证旧任务有无退化，默认权重不变。优先寻找确认脱手后仍可接稳的闭环示范。

本地与远端 audit.json 一致，权重 SHA256 为 8AFADC4F528C33DBB6190EE8AD0129CF1901D40A504237DE4554124D997B8B3E。两项回归测试通过，覆盖提前松爪、无球不稳和测试样本混入等错误。

## 首条运动撞落后稳定接回的示范

2026-12-10。沿用 motion_train44 训练分组、原动作范围及接触模型。按脱手时的仿真位置速度排序，离线搜索两段末端速度和重新闭合时刻。第一轮12个场景无成功。第二轮延长张爪时间并调整速度采样，在18个挑选场景中找到9组42号，第102个候选通过。没有提高张爪输出上限。finger_opening 表示单侧平均关节行程。不能将搜索命中率解释为随机成功率。

    python scripts/impact_intercept.py results/motion_train44 > results/rank.json
    python scripts/search_intercept.py results/motion_train44 results/new_search results/rank.json 18 12
    python scripts/export_intercept.py results/motion_train44 results/new_search/9_42.npz results/new_catch
    python scripts/render_impact_retry.py results/new_catch
    python scripts/audit_intercept.py results/new_catch
    python scripts/train_intercept.py results/motion_train44 results/new_catch results/new_pilot
    python -m pytest tests/test_intercept.py tests/test_impact_evidence.py tests/test_moving_dataset.py

原始结果在 intercept46、catch46 和 pilot46。远端从地面抓取重放，对照6000步无球稳定。撞击后164毫秒脱手，脱手32毫秒后才开始补救，脱手256毫秒后开始连续双侧夹持，持续12016毫秒。无触地。接稳后保持位置。录像从运动搬运开始，本地解码核对1024帧。三项回归测试通过。

expert.npz 包含同一示范的17个连续决策，不能算17次成功。用其与旧纠偏样本混合微调160步。同场景最长双侧接触12毫秒，最终落地。原26个留出场景全部落地，前5步平均距离74.53毫米。未替换默认权重。下一轮需要扩充不同运动和物体姿态下的成功示范，并采集偏离示范后的纠偏动作。

## 新增撞击仿真 more47

在原远程 Windows 环境复跑，使用新的输出目录替换下列 more47。依赖同级 motion_train44 和 intercept46。未使用留出组。

    python scripts/more_impacts.py results/motion_train44 results/more47 160
    python scripts/audit_more.py results/more47 rank
    python scripts/search_intercept.py results/more47 results/more47/search results/more47/rank.json 24 10 results/intercept46/9_42.json
    python scripts/refine_intercept.py results/more47
    python scripts/audit_more.py results/more47 audit
    python scripts/export_more.py results/more47
    python scripts/render_impact_retry.py results/more47/examples/9_62
    python scripts/audit_intercept.py results/more47/examples/9_62

对 9_34 同样运行最后两条。pytest 运行 test_more_impacts、test_intercept 和 test_impact_evidence，三项通过。原机器逐步复演并与记录比对。另一台机器从初态重算 9_34 时位置出现偏差，未通过严格一致性检查。本地使用远端记录的物理状态渲染并核验，复现实验应使用原机器。

12 条已有训练搬运轨迹，每条 80 次邻近扰动和 80 次较宽范围采样。4 次未撞中，1222 次观察窗内未触发，694 次触发补救。原动作序列仅在 9_34 接稳。挑选 24 个失败场景重新搜索，进一步调整其中 12 个的制动时机，在 9_62 接稳。audit.json 的 stats 为首次尝试，wins 包含后续搜索。两条示范均属第 9 组的近似来球，不能独立拆到不同训练和测试集合。宽范围的 160 次补救均未接稳。未重新训练网络。

两条成功轨迹从抓取重放，无球对照各 6000 步保持双侧接触。撞击时末端速度均为 0.144 米每秒，确认脱手后才调整夹爪。分别用 254 和 266 毫秒恢复稳定夹持，连续保持 12016 和 12006 毫秒，无触地。examples/manifest.json 列出两条示范，每条 expert.npz 含 17 个八帧窗口。

## 大幅搬运与脱手后快速张爪

在原 Windows 仿真环境按以下顺序复跑。输出目录必须是新的，整套复跑可在独立副本中沿用相同目录名。基础数据为 more47 和 motion_train44。原版多次撞击脚本也增加了 --wide 可选参数，默认仍保持旧轨迹。本轮录像使用 wide_impacts 的平滑过渡和完整一圈搬运。

    python scripts/brake_intercept.py results/more47 results/brake48 18 400
    python scripts/batch_intercept.py replay results/more47 results/brake48/10
    python scripts/wide_impacts.py results/wide49 96
    python scripts/batch_intercept.py search results/wide49 results/wide49/solutions
    python scripts/batch_intercept.py replay results/wide49 results/wide49/solutions
    python scripts/train_selector.py results
    python scripts/export_selector.py results 1_72
    python scripts/render_impact_retry.py results/selector49/1_72/video
    python scripts/audit_intercept.py results/selector49/1_72/video
    python scripts/audit_wide.py results

夹紧指令与原来相同，至少连续20毫秒完全脱手才允许补救。试验分支把补救阶段正向张爪指令上限从2提高到10，保持闭合上限不变。该设置超出旧策略动作映射范围，在仿真电机限制内，未做实机标定。18个筛选场景的两种搜索设置分别找到0和18条达标示范。搜索初始化和时序也有变化，不能单独归因于张爪速度。

大幅轨迹12组各96次，270次符合触发条件。每组按仿真相对位姿和速度挑3次搜索。34条成功示范逐步重放，覆盖12组，共487个八帧训练窗口。无球分支每组12秒双侧接触。运动范围及记录见 wide49/audit.json。所有成功均要求无触地和12秒连续双侧夹持。

selector49 使用旧融合网络初始化，在18条小幅示范上训练分类器。确认脱手时用8帧双视图、机器人和图像特征选一次动作序列，再按序执行，稳定后保持位置。未用34条大幅示范训练。训练场景18/18，原留出组0/26，筛选大幅组13/36。样本选择使用物体真值，不能视为随机成功率。未替换默认策略。

wide49/wide.mp4 为三次独立仿真拼接。首段为模型选取11_134动作并在1_72场景执行，重放时核对画面输入和选择结果。后两段为11_18、15_9的搜索示范。完整解码4293帧。pytest 的 test_wide_motion、test_intercept、test_more_impacts 和 test_impact_evidence 共5项通过。物理重放使用远端原环境，本地核对记录和成片。

## 加强红球撞击

在原远端环境复跑，使用未占用的输出目录。旧模式保持兼容，impact_retry 可加 --strong 启用 80 克与 1.15 倍初速。正式对照使用下列脚本。

    python scripts/strong_impacts.py results/wide49 results/strong50 1.4
    python scripts/audit_strong.py results/strong50 eval
    python scripts/strong_impacts.py results/wide49 results/heavy51 1.15 0.08
    python scripts/audit_strong.py results/heavy51 eval
    python scripts/search_strong.py results/heavy51
    python scripts/batch_intercept.py replay results/heavy51 results/heavy51/search
    python scripts/export_selector.py results 2_53 heavy51
    python scripts/export_intercept.py results/heavy51 results/heavy51/search/2_53.npz results/heavy51/teacher_video
    python scripts/render_impact_retry.py results/heavy51/2_53/video
    python scripts/render_impact_retry.py results/heavy51/teacher_video
    python scripts/compare_strong.py results/heavy51

12组各随机抽24个固定条件，保持夹爪、搬运和来球方向一致。质量改变时按比例调整球的惯量，分支单独复制模型。以2毫秒采样球与圆柱之间的接触合力，向量积分取模作为冲量。峰值依赖仿真步长和接触求解器。只计观察窗内撞击后持续脱离至少20毫秒且触发补救的情况。

288组全部撞中。原版、只提速40%、80克并提速15%的脱手数依次为71、72、211。峰值力中位数依次为111、139、204牛，冲量中位数为0.297、0.292、0.471牛秒。后者285组冲量增加。详细数据见两目录 paired.json。

补救评估另从各组选择冲量增幅超过15%且较有希望的场景，含额外对照样本。原选择网络在只提速组1/23、重球组0/24。重球组离线搜索6/24，6条均通过重放，未重训。对照录像2_53补救前逐步状态相同，左侧落地后定格，右侧脱手168毫秒后接回并稳定12秒。5项回归测试通过，覆盖质量隔离、方向保持、夹爪指令与成功判定。

## 2026-12-11 闭环训练及新轨迹测试

远端原环境执行。输出目录必须是新目录，复跑建议在独立副本下保留相同的目录名。沿用快速张爪设置，撞击前始终夹紧，连续脱手至少20毫秒才补救。每20毫秒重新观测，连续双侧夹持100毫秒后切换到位置保持，连续夹稳12秒且不触地才计成功。

    python scripts/wide_impacts.py results/fresh52 64 --fresh-mixed
    python scripts/feedback52.py results fit
    python scripts/feedback52.py results eval
    python scripts/batch_intercept.py search results/fresh52 results/fresh52/solutions --mixed
    python scripts/batch_intercept.py replay results/fresh52 results/fresh52/solutions
    python scripts/diagnose52.py results/fresh52
    python scripts/direct52.py results
    python scripts/audit_feedback52.py results
    python scripts/export_feedback52.py results 14_30
    python scripts/export_old52.py results 14_30
    python scripts/export_direct52.py results 14_30
    python scripts/export_direct52.py results 5_24

新随机种子52000，12条运动轨迹分组隔离，6组仅测试。768次中372次满足脱手条件。每个测试组按生成顺序取每种球最多4个符合条件的事件，共23个轻球和24个重球。没有按补救结果挑选。7个测试场景经另行搜索找到可行解，保存在 test_diagnostics 并排除于训练。搜索失败不能证明不可接回。

首轮用58条轨迹834个窗口训练45轮，融合网络每步选择一条示范并取其对应时刻动作。42/47次切换过示范。采图、处理和决策耗时中位数8.28毫秒，P95为11.11毫秒，未测实体控制延迟。固定选择和逐步选择均0/47，黑图1/47，黑图仍有机器人和触觉等输入。原18类选择器5/47。新训练组另得到10条成功示范，其中5条重球，共132个窗口。

第二轮 direct52 合并68条轨迹966个窗口训练55轮，直接预测三轴归一化速度与夹爪开合，每步重新读取8帧及同步状态。直接输出模型接稳2/47，均为轻球。第二轮在看过首轮结果后沿用相同场景，属于探索性比较。所有版本在24个重球事件均未接回。保留旧模型和默认入口，未部署替换。不能将本轮比例与以前按可达性筛选的13/36直接对比。

回归命令为 python -m pytest tests/test_feedback52.py tests/test_intercept.py tests/test_wide_motion.py tests/test_impact_evidence.py 。7项通过。两次离线重算出现约0.000003的速度指令偏差。对齐传感器启动时刻后仍有偏差，未确定单一原因。最终导出启用确定性计算，在仿真中逐步调用网络并保存输入、动作，再逐帧复算，保留绝对误差不超过0.000001的要求。只使用 live_ 目录中含 verified_predictions 标记的直接输出录像。测试录像内的 expert.npz 是重放观测与动作记录，不得并入训练。


确定性在线复核通过。14_30 和 5_24 分别复算15和17次预测，脱手后208和250毫秒接回。先运行 python scripts/render_impact_retry.py results/direct52/live_14_30，再运行 python scripts/audit_intercept.py results/direct52/live_14_30，另一个案例替换为 live_5_24。反馈选择器与旧版的失败对照存于 feedback52/comparison.mp4，使用 compare_strong.py results/feedback52 --feedback 合成。这个对照中的左侧模型是逐帧切换示范版本。直接输出版本的两段录像单独保存。

## 2026-12-11 重球扩样、专家纠偏和独立复测

本轮保留 direct52。expanded53/direct.pt 是实验权重，两机 SHA256 一致。沿用原网络、初始权重和 55 轮训练。24 组 3072 次 80 克撞击中有 1741 次满足筛选条件。每组按排名取 6 次，专家在这 144 次中找到 64 条成功示范。筛选有偏，不能把这个比例当作随机成功率。旧 68 条加新 64 条共 132 次独立撞击，其中重球 75 次。另有 33 条同场纠偏分支。总计 165 条序列、2253 个窗口。纠偏先扰动脱手后两步，确认沿用原动作会落地，再搜索修正，只监督第三步起的动作。

独立测试按新随机种子和六组轨迹冻结 67 例。50 克旧 3/31、新 0/31，80 克均 0/36。原测试旧 2/47、新 1/47。训练损失下降没有转化为泛化提升。成功要求空中接回、无触地、连续双侧夹持至少 12 秒。只验证了仿真。结果见 results/expanded53/summary.json。旧模型原测试沿用已保存结果。初次评估缺 torch 导入，修复后重跑完成。

专家案例 pair_23_12 的两条分支从搬运到脱手后前两步状态一致。左侧落地，右侧脱手 158 毫秒后重新夹住，保持 12008 毫秒。comparison.mp4 为完整对照，highlight.mp4 截取第 12 至 19 秒。全片及短片分别解码通过 1480 和 350 帧。专家通过仿真试错选择动作。单次示范无法证明网络能在线复现。

复核命令如下。重新生成时在独立输出目录准备原有训练数据、模型和测试依赖，避免覆盖已有实验。

    python scripts/expand53.py results/heavy53 generate
    python scripts/expand53.py results/heavy53 search
    python scripts/expand_samples53.py results old 4
    python scripts/stream53.py results
    python scripts/benchmark53.py results generate
    python scripts/benchmark53.py results old
    python scripts/train_expand53.py results
    python scripts/benchmark53.py results new
    python scripts/audit_expand53.py results
    python scripts/report53.py results
    python scripts/export_pair53.py results 23_12
    python scripts/render_impact_retry.py results/expanded53/pair_23_12/failed
    python scripts/render_impact_retry.py results/expanded53/pair_23_12/corrected
    python scripts/audit_intercept.py results/expanded53/pair_23_12/corrected
    python scripts/compare_strong.py results/expanded53/pair_23_12 --repair
    python -m pytest -q tests/test_expand53.py tests/test_feedback52.py tests/test_wide_motion.py tests/test_impact_evidence.py

上述回归测试 15 项通过。新旧模型同场配对、物理记录与训练清单已复核。下一步可从网络实际追偏的状态开始搜索专家动作，另设新轨迹复测。

## 2026-12-11 从旧模型实际动作接管的专家纠偏

本轮在 Windows 训练机运行 MuJoCo。policy55 保留网络结构，从 direct52 微调 8 轮，学习率 0.00001。相较 expanded53，初始化和训练轮数也有变化，不能将差异单独归因于纠偏数据。三个权重分开保存。

新训练组 8 条搬运轨迹各 64 次撞击，按原排序每组取 6 次做搜索，在 48 次中找到 14 条成功示范。加上 heavy53 已有的 64 条，共 78 个专家曾经成功的场景。direct52 独立接住 25 次，53 次落地。在落地案例中，保留模型的前两步后专家救回 42 次，缩短到一步又救回 10 次，余下 1 次搜索未成功。44 条纠偏来自重球。每步 20 毫秒。先核对两分支共享动作和接触记录，随后只训练接管后的动作。原示范 165 条加新示范 14 条和纠偏 52 条，共 231 条序列、3083 个窗口。纠偏复用撞击，不能按 231 个独立场景计数。

视频在 results/policy55/pair_22_77。左侧回放旧模型记录的 12 步动作，右侧前两步相同，专家离线搜索接管。两边完整回放与记录的接触轨迹一致。80 克红球撞击，脱手后 218 毫秒重新夹住，连续保持 12014 毫秒。无球对照保持 6000 个物理步。全片 1489 帧，短片截取第 12 至 20 秒共 400 帧。独立复算网络输出时，最大绝对误差约 0.00001097，未通过 0.00001 的严格阈值，夹爪符号一致。视频采用与原日志逐项精确相同的动作回放，不能声称重新推理完全一致。详见 takeover.json 和 corrected/audit.json。

新测试使用种子 55000，按另外六组轨迹、两种球重，各取前五个有效脱手案例，训练前固定在 frozen.json。每个模型独立闭环运行，无专家接管。成功要求圆柱未触地且末尾连续 6000 个物理步双侧夹持。仅验证仿真。完整配对结果见 results/policy55/summary.json。

复现时使用独立结果目录，保留 direct52、expanded53、heavy53 和它们引用的原始训练文件。生成脚本要求 policy55 尚不存在。训练和评估使用 GPU。

    python scripts/generate55.py results
    python scripts/collect55.py results heavy53
    python scripts/collect55.py results policy55
    python scripts/policy55.py results direct52
    python scripts/policy55.py results expanded53
    python scripts/policy55.py results train
    python scripts/policy55.py results policy55
    python scripts/policy55.py results report
    python scripts/export55.py results 22_77
    python scripts/render_impact_retry.py results/policy55/pair_22_77/failed
    python scripts/render_impact_retry.py results/policy55/pair_22_77/corrected
    python scripts/audit_intercept.py results/policy55/pair_22_77/corrected
    python scripts/compare_strong.py results/policy55/pair_22_77 --repair
    python -m pytest -q tests/test_policy55.py tests/test_expand53.py tests/test_feedback52.py tests/test_wide_motion.py tests/test_impact_evidence.py

验收结果为 23 项回归测试通过。新测试轻球 30 次，direct52 接稳 1 次，expanded53 接稳 2 次，policy55 为 0 次。重球 30 次均为 0。未替换旧权重。两机报告一致，新权重 SHA256 为 c7635ad105e6d1477f80beb894991d4be240df5fbe944c329be5ef6ac189e619。建议在新的诊断组先测真实相对位置和速度能否改善控制，再决定视觉训练方向。

## 2026-12-11 输入诊断和整帧 Transformer

全部结果来自 MuJoCo。旧模型未替换。重现时使用独立结果目录并准备前述数据和权重。训练机 Windows、RTX 5070。以下命令从仓库根目录执行。

### 输入与容量诊断

用 231 条轨迹、3083 个窗口逐步回放。检查上一动作、七个关节位置和速度、动作标签、相邻窗口重叠、20 毫秒间隔。未发现整帧错位。用私有仿真副本刷新运动学，用雅可比计算圆柱中心相对夹爪抓取点的世界系速度，包括夹爪旋转引起的速度。刷新前后相对位置差中位数 0.48 毫米。原网络的固定归一化会截断部分关节值，例如第二关节位置有 463 个窗口超过截断范围。

旧颜色检测器在 14 个窗口末帧未检测到圆柱，另有 42 个窗口末帧错误定位超过 128 像素（512 原图）。分割复核发现这 42 次选中的绿色区域均与圆柱无重叠，41 次圆柱完全不可见。新测试的 68 个初始决策时刻均有重叠。分割仅用于核验。详见 diag56/inputs.json、masks.json、outliers.json。

冻结 direct52 编码器，新训练三层动作头。相同示范、初始化种子和训练轮数。fresh56 采用新种子 56000，在六组轨迹中固定 68 次有效脱手。视觉加状态接稳 4 次，再提供当前三维相对位置与相对速度接稳 5 次，去掉图像及二维视觉特征只留机器人状态和真值接稳 3 次。加入真值后有 3 次新成功、2 次原成功丢失。去掉标准化真值会改变第一步动作。探索性加宽动作头从 136996 到 310852 个参数，训练平移动作归一化平均绝对误差从 0.0216 降至 0.0188，仍接稳 5 次。所有版本 36 次重球均失败。单个随机种子和少量轨迹不能排除感知或控制瓶颈。真值仅供诊断。

    python scripts/benchmark53.py results fresh56
    python scripts/state56.py results
    python scripts/diagnose56.py results train
    python scripts/diagnose56.py results eval
    python scripts/diagnose56.py results wide
    python scripts/outliers56.py
    python scripts/masks56.py results

### 整帧模型

每帧 RGB 展平后经一次线性映射进入 128 维，与 48 维状态投影和时间位置编码相加。连续 8 帧跨 140 毫秒，4 层四头 Transformer，最后一个时间步经两层输出平移命令和夹爪开闭。没有 CNN、图像分块、颜色坐标、局部裁剪或物体真值。状态包括 27 项机器人与触觉观测、7 项前一动作、7 个关节位置和 7 个关节速度。仿真仍负责判断脱手触发和接回后保持。成功标准为不触地且连续双侧接触至少 12 秒。模型只负责追赶阶段。

128 版从头训练 45 轮。正常 2/68，黑图 0/68，全部 68 次第一步动作发生变化。黑图仍保留机器人状态。与前述冻结编码器实验同时改变了结构、初始化和输入，不宜直接归因于某一个因素。whole57/input_17_3 提供实际八帧、同步状态及窗口，已与保存的第一步预测核对。

测量脱手触发时及之前 20 毫秒的可见轮廓。128 下宽高中位数分别 9、11，轮廓中心位移中位数 2.14 像素，6 次不到一像素。256 下相应为 20、22.5、4.27，均超过一像素。轮廓中心也受遮挡影响。两次独立渲染发现个别颜色通道差 1，改用同一原始画面核对预处理后 136 帧完全一致。

    python scripts/whole57.py results train
    python scripts/whole57.py results eval
    python scripts/pixels57.py results
    python scripts/example57.py results

### 256 整帧对照

重新回放原轨迹，从 512 渲染独立缩放到 256。保留 4700 帧，滑窗复用，共 3083 个训练窗口。按 20 毫秒核对时间，逐帧核对关节位置与速度，逐窗口核对全部 48 维状态与动作。复渲染缩至 128 和旧全景图的通道平均绝对差为 0.035/255，最大差为 6，2776 帧完全一致。没有用插值放大旧 128 图。相同训练轮数、学习率、有效批量 64，256 每次计算 16 个样本再累计梯度。分辨率改变同时增加了全连接投影参数，随机初始化和数值计算也会不同。fresh56 是反复使用的对照集。另用 seed 58000 固定新测试，两版均用 CPU 推理。只在仿真中验证，不代表实机实时性能。

    python scripts/render58.py results
    python scripts/whole58.py results train
    python scripts/whole58.py results eval
    python scripts/paired58.py results generate
    python scripts/paired58.py results 128
    python scripts/paired58.py results 256
    python scripts/paired58.py results report
    python -m pytest -q tests/test_whole58.py tests/test_whole57.py tests/test_state56.py tests/test_policy55.py tests/test_expand53.py tests/test_feedback52.py tests/test_wide_motion.py tests/test_impact_evidence.py

回归测试 29 项通过。详见 whole57、whole58、fresh58 的训练记录、配对结果与逐次动作和接触日志。

验收结果。128 和 256 的参数分别为 7100484 和 25974852。复用集分别为 2/68 和 1/68，黑图均 0/68。256 在黑图下的全部第一步动作均有变化。新集两版均 3/66，其中两个共同成功，各一个独有成功。两批重球共 72 次均失败。未替换原模型。单次训练不足以确认微小差异。两机对照报告与权重哈希相同，见 whole58/audit.json。

    python scripts/audit58.py results
    python scripts/export58.py results fresh56 17 50
    python scripts/export58.py results fresh56 2 52
    python scripts/recheck58.py
    python scripts/render_impact_retry.py results/whole58/fresh56_17_50/video
    python scripts/render_impact_retry.py results/whole58/fresh56_2_52/video
    python scripts/audit_intercept.py results/whole58/fresh56_17_50/video

视频回放原闭环动作，核对物理接触序列。成功案例脱手后 162 毫秒接回，持续 12006 毫秒。失败案例落地。重新渲染逐步复算的最大动作误差分别为 0.00003314 和 0.00005436，未过 0.00001 的严格阈值。另跑两次独立闭环复核，成功和失败结局各自一致，逐步动作和接触记录未精确复现。完整录像和短片已解码检查。没有筛选或替换首次测试成绩。
