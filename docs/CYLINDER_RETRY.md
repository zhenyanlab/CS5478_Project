# 连续松手与落地重试

从项目根目录运行以下命令。新实验使用空目录，避免覆盖原始轨迹。

    python scripts/continuous_retry.py results/new_retry 31 5
    python scripts/check_retry_actions.py results/new_retry
    python scripts/render_retry.py results/new_retry
    python scripts/check_retry_video.py results/new_retry

成片 results/retry05/retry.mp4 共4487帧，50fps，89.74秒。松手窗口5倍慢放，右侧为观察特写。轨迹共39070个2ms物理步。动作重放3907步与原始记录吻合，检查脚本按本次种子和五轮结果验收。

地面控制使用仿真物体位姿，空中补救使用已有融合权重，位置保持与换位由规则控制。前3次和第5次均真实脱手后连续双侧保持12秒。第4次触地计失败，随后从实际落点重新夹起。另一次六轮探索在第6次滚远后捡取失败，保留于 results/retry01。该演示不代表任意落点均可恢复。
