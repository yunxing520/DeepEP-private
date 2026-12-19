# R5C：减少 cooperative 半 K128 的每 group 调度开销

基线为已记录447081ee/197cf5ae的R5B。R5B功能正确但16个冷缓存对照点均退化，BS448均衡case4达到120%～125%。半权重producer只处理一个K-group后返回顶层循环；循环再次检查sender、当前gather、activation和returning。因此先测试更粗的调度粒度，保持双AIV和跨fragment流水。

新增编译期HALF_QUANTUM选择1/4/16，默认1保留R5B；其他值、half关闭时非默认值在compiler前拒绝。Cooperative::WeightStep在一个调用内推进至多quantum个group。每个group仍Peek当前cursor，首次/新fragment或phase仍检查全部InputFlag/ActFlag；任何未就绪立即返回，不重复空转poll；Produce和Advance的原始顺序不变。Cursor结束返回false。允许跨column，但绝不绕过新fragment/phase就绪检查，也不绕过L1 empty。

首轮重点quantum16（GMM1 K=16组，GMM2 K=5/6组），以quantum4对照粒度。未测前不声称收益。

TDD：先红selector/生产序列/未就绪不推进/quantum边界测试；实现后绿30原有合同+新增测试。尽可能直接提取实际C++ WeightStep和Cursor执行，比较两shape、稀疏/空专家/尾fragment与oracle，确认批量不改变每个core的weight任务顺序。

四shape隔离编译后保存代码检查点；使用只属于DeepEP-gpt的主工作树同步保护。两case Golden1→448→1，然后按上传快照重读版本，冷cache同stream L2+激活/64KiB NOP/A5/算子ACLGraph，SuperKernel关、Static固定shape，两case、两load、BS1/448、8replay丢前三，ABBA/BAAB、真实span。

失败和无收益同样归档候选代码、原始rank/replay、profiler、汇总、说明和验收，及时commit/push/bundle。不能把R6 metadata混入本轮。R6已独立编译四shape，可以随后单独测。

R5B独立half trace计划在r5b-half-trace-plan.md，已有隔离原始复制half-trace-source，尚未实施/测试。先完成批量调度候选和验证，再用trace区分AIV1 poll/weight/通信和跨fragment GMM1/SwiGLU/GMM2的实际区间；trace不能替代性能。
