# 首次 half trace 启动失败

原始run：`fragment-case4-20261217T190934Z-2063394`。所有rank启动时在benchmark第63行导入reference函数失败：`ModuleNotFoundError: No module named 'liquid_ep16'`。本次尚未初始化NPU，也未执行算子，没有性能样本；自动汇总的64个缺失检查是case4的BS/load/rank缺失，不是64个内核错误。case3未启动。

原因：隔离runtime包只复制scripts，遗漏benchmark依赖的`experiments/megamoe/tests/w4a8/liquid_ep16.py`。修复为在同一runtime tar中补带原reference文件，保持CANN、SHMEM拓扑、共享设备锁、量化kernel和11:00截止不变。原打包器从half trace检查点复制为`prepare-half-trace-runtime-before.py`，修复后打包器保留在本目录validation。

原始console gzip、run.log、stdout/stderr、收集脚本、manifest和缺失检查均保留。候选内核源码已在`../20261218_half_trace_checkpoint`的48547546提交保存，未更改。修复后的重跑另存`../20261218_half_trace_validation`，不覆盖本记录。

**未按范式验收。** 本次为诊断启动失败；无阶段交集或性能结论。
