# 可移植复核工具验证记录

首轮本地调用给出`goal-status-before-r23`这一直接summary目录；工具最初仅接受record目录下的`summary/`，实际失败为`FileNotFoundError: [Errno 2] No such file or directory: '/private/tmp/megamoe-goal-1217/goal-status-before-r23/summary/experiment-inventory.json'`。该失败发生于输入读取前，不产生性能数据。

修正为同时支持record目录与直接summary目录。后续成功输出保存在`portable-verification-current.log`。最终export将使用真实final record，并保存独立的`portable-verification.log`；如失败则终止export，不声明复核通过。

该工具只需Python标准库，验证inventory中的manifest SHA，并从已保存的各pair原始16rank×8replay数据重新计算丢前三后的同类10样本P50。它不新增NPU性能、不复核全部profiler任务边界，也不替代范式验收。
