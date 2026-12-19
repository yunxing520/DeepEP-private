# 20261218_half_trace_checkpoint

独立动态诊断保留双producer、真实UB事件、quantum就绪与drain。展开计时止于原V_MTE3完成之后、L1 empty之前；half模式decoder允许AIV1展开。quantum1/16的两个动态二进制各包含case3/case4。trace为标量观察，不能等同网络/引擎利用率或替代正常验收性能。宽泛unittest误载pytest文件的失败也原样记录，随后36项相关正常回归通过。

36项相关CPU检查、2个隔离bisheng二进制通过。候选完整差异、文件SHA、红绿/编译原始输出、生成源码/二进制hash和运行脚本已保存。正常主工作树未应用这些候选，未测硬件性能。

**未按范式验收。** 尚待：隔离NPU两case两load BS1/448 trace；lane完整性/overflow/同rank阶段交集审计。快照SHA-256 04c7ed9866729a315335dd726a0076fe619cf3fc5325dd88111e63817aa8ef67；在线revision未知，02:41仍3380004。
