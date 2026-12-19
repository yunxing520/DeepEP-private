# 20261218_R7_credit_prefetch_checkpoint

R7第二producer按Cube累计K256消费进度最多提前三个L1 slot；credit不足立即返回sender/gather/activation调度。原硬件L1 empty保留。GM progress使用WorkerFlag之后独立plane，分配/初始reset配套更新；默认关闭，原就绪检查保留。实际C++108组合277020任务检查三槽上限、延迟消费进度与禁用分支，并逐任务与oracle一致。此机制尚未NPU验证，不能声称收益。

35项相关CPU检查、4个隔离bisheng二进制通过。候选完整差异、文件SHA、红绿/编译原始输出、生成源码/二进制hash和运行脚本已保存。正常主工作树未应用这些候选，未测硬件性能。

**未按范式验收。** 尚待：主工作树Golden1→448→1；冷缓存ABBA/BAAB两case两load BS1/448逐rank/replay；在线标准/StaticKernel解释/BS1 P99/78点。快照SHA-256 04c7ed9866729a315335dd726a0076fe619cf3fc5325dd88111e63817aa8ef67；在线revision未知，02:41仍3380004。
