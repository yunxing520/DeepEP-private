# R5C：cooperative 半 K128 按 4/16 个 group 调度

R5B 功能正确，但冷缓存16个快速点/order全部退化。本轮测试一个具体假设：AIV1每生产一个group就回到sender/gather/activation/return顶层调度可能产生额外开销。新增编译期开关HALF_QUANTUM=1/4/16，默认1保持已记录R5B。WeightStep一次最多推进quantum个group；每次Peek后继续执行新fragment/phase的全部InputFlag/ActFlag检查，未就绪立即返回且不Advance，原始L1 empty和硬件事件依赖不变。不能据此假定性能会改善。

33项CPU检查通过。直接提取实际C++ WeightStep与WeightCursor执行54个routing/quantum组合、138510个权重任务，与oracle逐任务相同；pending flags不推进。quantum4和16分别四shape隔离bisheng编译通过。红/绿输出、实际C++ fixture、生成器、编译原始输出和运行脚本均保留。本次尚未执行主工作树Golden或硬件性能。

**未按范式验收。** 先以quantum16执行两case BS1→448→1，再按可读快照同stream L2三独立buffer/仅回装激活、64KiB NOP、A5拉齐、算子ACLGraph，SK关闭，固定shape，均衡/P99，BS1/448，8replay丢前三，ABBA/BAAB并保存真实span。之后独立验证quantum4。R6 metadata与half trace不混入候选。本检查点只有代码与编译/CPU证据，无本轮性能收益结论。

本轮重新读取上传快照并核验SHA-256 04c7ed9866729a315335dd726a0076fe619cf3fc5325dd88111e63817aa8ef67。在线最近一次R5B读取返回3380004，revision未知，不能声称版本一致；性能测试前重新尝试读取并保留结果。固定shape结构符合CANN9.2定义，但op_compiler API包流程未执行；客户适用解释、BS1 P99离散和78点扫描仍待完成。
