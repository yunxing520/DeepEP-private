# R8：小batch dispatch payload走SHMEM peer-pointer MTE

R6 metadata候选完整冷缓存结果：16/16点都慢于同场串行baseline，+9.99%～30.93%。8192准备/边界、320保留A5组、96 Golden零误差，仍未按范式验收。R4/R6独立会话比较不能证明metadata的独立收益。R7B完成credit通过两case BS1→448→1/变路由graph，96rank零误差，正常冷缓存正在测；R7B性能未出之前不替代当前代码。

参考已有`ryan-reference/dispatch_ep16.hpp`、`combine_kernel.h`的peer-address MTE流水和buffer退休规则，及R6实际可用的`aclshmem_ptr`小metadata。下一候选从`r6-current-source`建立独立`r8-source`，保留stage overlap、metadata选项、单AIV全K256、gather8和大batch URMA。新增明确的`dispatch_small_mte`默认false选择，传播到native动态/固定shape、URMA包装和acceptance脚本，不能借metadata选项暗改语义。

小路径条件 `Wire::slots <= 128`（BS<=16）；保留现有逻辑packet大小128，内部按8-row staging分段。每段用cooperative `gather` UB（H*8+32B）完成GM→UB→SHMEM peer GM，MTE2_MTE3用同TPipe已保留copyEvent，MTE3_S完成之后才能复用同bank。全部逻辑packet的数据和scale均完成后，用该scratch前32B和`PublishDone`写累计PacketTx+1，保留receiver `(mapped%slots)/128+1`与BaseRx规则；不按8-row子段提前发ready。Sender.Step返回后GatherStep/ProjectStep可以安全复用scratch。

不分配额外UB，不占用反量化/Projector的bank；只允许gather8，先拒绝无dispatch overlap、gather1、非bool等不支持组合。默认false、大batch路径仍用RO/SO/同QP Quiet；保留原跨BS handshake与reset。实际MTE提交完成不是远端消费者完成，仍靠原WorkerFlag/旧phase握手保护跨重放源和destination。

先测试真实Sender.Step提取的C++队列/UB生命周期：Q和scale在ready前都已完成，短scale无越界，0/1/8/9/127/128-row及多packet保留逻辑序号，slots>128和关闭flag继续URMA。同组代码用于静态source生成，检查四fixed shape中BS1小路径、448回退路径与缓存身份，运行35相关回归/metadata模型。测试先红再实现，保留失败。

四shape编译后Golden两个case BS1→448→1/变路由ACLGraph，只有通过才进入同stream严格cold ABBA/BAAB8replay两load BS1/448。整候选相对同场baseline的结果与R6跨会话参考都保存，不把回退大batch跨会话波动视为收益。候选代码、原始逐rank/replay、profiler、汇总和逐项验收提交/推送/bundle。若R7B实测有更好收益，再单独组合，不能把组合代码归入原R7B或R8数据。

后续Combine MTE应作为独立尝试，在明确返回packet/接收生命周期后实施；当前R8只测dispatch。热expert单次调用内decoded weight复用也需独立容量/流量模型；不重用上一调用热权重。
