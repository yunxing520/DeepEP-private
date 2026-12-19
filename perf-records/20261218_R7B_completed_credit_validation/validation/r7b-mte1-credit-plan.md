# R7B：GM credit 必须反映实际MTE1完成

R7 NPU：case4 BS1→448→1 eager和ACLGraph全部通过；case3 BS1 eager 16rank零误差，变路由graph replay在`liquid_ep16.py:211`输出同步507011，未完成case3 graph。完整失败已提交729ca147；不能声称根因已确定。

静态可确认的缺口：`liquid_gmm.hpp:gmm::Consume`在PIPE_MTE1发出L1→L0和empty arrive；`liquid_fragment.hpp:MatmulBatch`随后直接用scalar `WriteGmBypassDCache`发布sequence+1，没有MTE1→S完成依赖。函数返回不等于异步MTE1已完成。旧实际C++测试只验证WeightStep，并由host直接供应“已经消费”的credit，因此没有检查Cube发布是否早于真实消费。

假设：scalar可能已公布后续K group credit，AIV1在尚未激活的未来任务上进入L1 empty等待，不能返回本地SwiGLU；Cube等待该激活，形成循环。case3稀疏路由重放触发这一时序。需要实验，不把507011直接视为已证实死锁。

下一步在独立`r7b-source`从原r7-source复制（不动原候选/主代码），先写实际C++检查：提取MatmulBatch的prefetch发布分支，stub把Consume视为异步MTE1队列、GM store走S；credit不得大于完成的MTE1。原分支应红。禁用prefetch时不增加GM写或同步。加入同PIPE的`SetFlag<HardEvent::MTE1_S>(3); WaitFlag<HardEvent::MTE1_S>(3);`后再写ProgressFlag；只放在streaming+halfProducer+halfPrefetch分支内，不修改全局gmm::Consume。

用实际源码提取测试证实完成依赖，然后原35 CPU+实际C++108组合277020任务保持通过，四shape编译。生成新隔离runner/build和R7B marker；Golden两case BS1→448→1变路由graph，再同范式冷缓存ABBA/BAAB8replay两load BS1/448。每group MTE1→S可能降低Cube发射并行，性能必须实测；未通过Golden不进入性能验收。代码/红绿/编译/原始rank-replay/汇总/失败一起记录、提交、推送和bundle。

03:36实测修正：CANN9.2无`HardEvent::MTE1_S`，首次四shape编译在首shape即报错；源码及完整编译输出已单独保存。依据本地CANN实现中`MTE2_S`实际用法，改为`MTE1_MTE2(3)`→`MTE2_S(3)`的传递完成依赖。Cube的原MTE1_MTE2 ring事件占0～2，新增同步用3，不修改原slot信号。实际C++模型也改为仅有这两种可用事件，第一次拒绝旧不存在事件；新链须通过4096异步group并保留禁用分支零额外同步/GM store。模型不是NPU根因或性能证据。

R6 metadata现阶段独立NPU验证，其源代码保留所有quantum但不启用half；R7B的同步不能混入R6数据。若该修复不能消除case3 graph失败，回到实际NPU证据继续检查，保留本次失败。
