# 78点运行次序与截止控制

每个进程只运行一个case/order/batch，batch最多8个BS。先ABBA的10批、两个case覆盖全部78点和两负载，再运行BAAB；快速点两方向均完成后才冻结候选。每批完成通知后立即启动下一独立NPU批次，同时归档前一批原始rank/replay/profiler、二进制source SHA、准备/A5与正确性检查，并提交/push/bundle/sync。主Git在sync完成前不推进下一提交。

启动由`prepare-scan-78-runtime.py --variant r10|r11|r2-current`创建的固定脚本，示例：`ssh ubx1 'docker exec my_megamoe_node0 bash /data03/rrh/code/improve/DeepEP-gpt/analysis/goal-20261217/run-scan78-r11.sh case3 abba 0' > run-scan78-r11-case3-abba-0.log 2>&1`。最外层timeout覆盖设备锁、idle等待、编译与运行，TERM预留30秒后KILL，整个NPU进程不超过11:00；内层原deadline/device lock也保留。候选选择需依据同场快速点，不从CPU、阶段区间交集、跨会话比较推断收益。R2-current表示当前代码默认关闭其他候选的四fragment计算路径，与同场串行baseline比较，不宣称二进制等同早期R2。

建议最迟05:20启动完整首轮，优先保证78×两case×两负载覆盖；不要仅按前几批报告全扫描。所有启动仍使用已验证EP16 device lock与11:00 deadline/TERM清理。外部GPU占用、编译失败、未完成批次逐项保存，实际完成点数明确列出。

完整快速ABBA/BAAB约8分钟（R9首次等待/构建延长到19分钟）；完整78点两方向大约为快速点的39倍，需预留多小时。先覆盖所有点可让截止时保留完整首方向，第二方向不足时按实记录，不冒充完成。

范式快照SHA04c7ed9866729a315335dd726a0076fe619cf3fc5325dd88111e63817aa8ef67；在线revision、客户特定StaticKernel API包、低BS离散P99须单列。扫描数字不消除这些待验收项。
