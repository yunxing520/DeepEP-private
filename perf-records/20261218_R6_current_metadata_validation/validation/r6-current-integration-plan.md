# R6 metadata 在当前 quantum 代码上的集成

沿用 r6-metadata-plan.md 的发布次序和 SHMEM 单写者设计。当前副本基于主源码0dd000fb；正式记录分支HEAD d95c8ca1只含已保存候选，不改变主内核。

- [ ] 测试 test_dispatch_metadata_mte.py 先验证非法组合在编译器前失败、metadata和quantum/gather在完整shape中一同保留、未启用streaming时走原URMA。
- [ ] 仅复制R6相对197cf5ae的metadata kernel块；int4_native.py加参数、校验、宏、环境和with_static_shape传递，保留全部HALF_QUANTUM。
- [ ] benchmark加独立dispatch_metadata_mte候选字段和编译参数；trace组合仍拒绝，正常baseline开关false。
- [ ] 原5项metadata检查、3项集成检查及当前quantum/fragment回归通过；两case BS1/448完整shape分别编译。
- [ ] 候选在独立source和build目录运行Golden1→448→1，然后严格冷缓存ABBA/BAAB两case两load8replay，profiling原始rank/replay和准备顺序审计。
- [ ] 保存候选完整文件与diff、红绿/编译/原始性能/汇总/逐项验收，提交、推送和bundle。整体在线revision、StaticKernel特定API解释、BS1 P99离散与78点保持待验收。

R7与half trace仍优先使用NPU。R6本阶段只准备源码和编译，隔离副本不整文件覆盖主实现。
