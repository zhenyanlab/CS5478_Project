# RGB8 大参数策略实验

## 本轮目标与边界

用户授权将输入改成8张图片试验，并增大参数。旧的数值模型 `results/controlled_release_v1_20261208/model/best.pt` 保留。

新策略输入是8张128×128 RGB图片，加8步34维机器人/触觉/上一动作。物体相对位置、速度、姿态、角速度的12维真值不送进网络。相机固定在世界坐标，不根据物体真值自动跟随；图片无文字、时间或成败标签。首个恢复动作前已经采到8张真实时序图片，不复制首帧补齐。

这不是纯图片策略：27维机器人与触觉信息和7维上一动作仍保留。老师生成动作标签、完全脱手门控和成败验收仍读取仿真状态。关闭夹爪及抓稳后的固定保持规则沿用旧实验。因此不宣称全链路仅靠视觉、真实机器人可用或达到原仓库 SUCCESS_NEW。

## 网络

`RGB8 → 每帧共享CNN → 8×128视觉特征 → 拼接8×34机器人输入 → 投影128维 → 4层Transformer → 3维平移命令`

- CNN：4层3×3卷积，通道16/32/64/128、步长2；空间池化4×4，线性映射到128维。
- Transformer：宽度128、4个注意力头、前馈宽度512、4层；整个窗口都是过去和当前的观察，不包含未来帧。
- 参数 **1,183,139**，旧模型70,659，约16.74倍；随机初始化，视觉编码器和控制网络共同训练。
- 视觉表示是学习得到的隐特征，不是明确的物体坐标标签；没有图像解码器。

## 数据与验收

为对照旧方案，沿用原始场景划分：32条训练轨迹、8条验证轨迹、12个测试场景。数据规模很小，这轮用于检验图像输入链路；增大参数不等于已经提高泛化能力。

只有通过连续物理验收的专家轨迹进入监督数据：完全脱手至少20ms再恢复、重新抓住后双指连续握持12s、全程不接触地面。训练按验证误差选权重，固定模型后一次性评估测试集。旧模型12/12结果仅作为同场景历史基线，不能据此认定视觉更好。

三组闭环对照：

1. `normal`：真实连续8帧。
2. `black`：全部图片替换为黑图，机器人状态保留。用于检查视觉分支是否影响行为；黑图属于分布外输入，单独失败不能证明学会了物体运动。
3. `repeat_latest`：把当前最新帧重复8次，机器人历史不变。用于检查这组任务是否需要视觉时序信息。

成功率全部保留在分母中，不剔除失败场景。推理和渲染耗时单独测量，但物理时间当前不会因计算耗时自动流逝；没有模拟真实相机延迟，因此不把仿真成功等同于达到实机实时性要求。

## 命令

在远端 `F:\CS5478_Project` 执行：

```powershell
.venv\Scripts\python.exe scripts/train_visual_release.py generate --out results/visual_release_rgb8_20261209
.venv\Scripts\python.exe scripts/train_visual_release.py train --out results/visual_release_rgb8_20261209 --device cuda
.venv\Scripts\python.exe scripts/train_visual_release.py evaluate --out results/visual_release_rgb8_20261209 --split validation --device cuda
.venv\Scripts\python.exe scripts/train_visual_release.py evaluate --out results/visual_release_rgb8_20261209 --split test --device cuda --render
.venv\Scripts\python.exe scripts/train_visual_release.py evaluate --out results/visual_release_rgb8_20261209 --split test --device cuda --image-mode black
.venv\Scripts\python.exe scripts/train_visual_release.py evaluate --out results/visual_release_rgb8_20261209 --split test --device cuda --image-mode repeat_latest
.venv\Scripts\python.exe -m pytest tests/test_visual_release.py tests/test_controlled_release.py tests/test_model_loader.py tests/test_ground_drop.py -q
```

已有数据、权重、评估汇总禁止覆盖，重新试验使用新目录或 `--model-dir`。产物包含原始RGB数据、时间戳、场景ID、老师动作、checkpoint、训练曲线、逐物理步接触记录、对照汇总和视频。

## 进度

实施记录见 `results/visual_release_20261209_work/PROGRESS.md`。最终训练和测试数据将在完成后追加，不把启动训练当作成功。

## 已完成的真实训练

远端 `F:\CS5478_Project\results\visual_release_rgb8_20261209`，RTX5070 实际 CUDA 训练，250 epoch，按验证集误差选择 epoch181。监督验证 MSE 从0.353827降至0.000105593；权重发生实际变化，独立加载结果误差0。训练约25.75s；样本规模很小，耗时主要在物理轨迹生成与闭环验收。

模型参数1,183,139，checkpoint大小4,752,831字节（4.75MB，约4.53MiB）。SHA256：`db91c0947992763be100f1a617718516130a793476eb63e91ae899e9a6b90dcd`。

专家轨迹40/40通过，32训练场景224个决策样本，8验证场景56个样本。图像张量为 `[224,8,128,128,3]`，uint8；机器人输入 `[224,8,34]`。数据SHA256、时间间隔、维度、有限数值、场景分离已独立核对。

验证集闭环8/8成功。预先测得遮黑图片后的动作平均变化仅0.0001857，因此存在网络忽略图像、主要依赖机器人状态的可能，需以闭环消融进一步检查；不能仅凭成功率或参数增长宣称视觉能力提升。

## 最终对照结果

正常图像、黑图、重复最新帧三组测试均为12/12；验证集全部样本的正常/黑图平均动作差约0.000135。这轮实验没有证明图像对任务有实质帮助，也没有证明8帧优于1帧。固定圆柱体、较窄的掉落条件及机器人状态输入形成了明显的捷径风险。

后续实验已改为真正持有的小球脱手，扩大物理随机化，并将新策略网络输入限定为8帧RGB。旧实验权重和源码快照保留于 `results/visual_release_rgb8_20261209`；结果不能外推到随机小球任务。新任务见 `docs/SPHERE_RANDOMNESS_ACCEPTANCE.md`。
