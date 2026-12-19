# R9：按本次fragment只初始化实际会读取的GM flags

目标：继续改善stage overlap，而非增加另一组通信变体。R3～R5C并行机制虽存在真实阶段交集，但整候选都退化；R7B性能汇总进行中。当前MIX每次把`capacity*88+28`个128B单写line全部清零。BS1 case4 capacity41，需清3636条、465408B，远大于实际激活行。按CostModel/cannbot“减少热循环同步和多余内存流量”方向，独立减少初始化工作，仍保持原依赖。

从`r6-current-source`创建`r9-source`，metadata/small-MTE/prefetch均关闭。先保持双producer关闭，选择R4较少退化的单AIV全K256/gather8并行基线；不把R8新payload代码混入。新增`dispatch_active_flags`默认false，native动态/固定shape、URMA继承包装及acceptance CLI/报告一致传播。

候选初始化沿用`Cursor.Next(ends,experts,batch)`枚举本次真实fragment，全部AIV1扫描相同device ends。每个fragment：worker小于GMM1列数`2*I/256`时清phase0对应TileFlag；小于GMM2列数`H/256`时清phase1对应TileFlag；worker小于fragment rows时清自己的ActFlag和InputFlag，28个worker天然截断。每个worker始终清自己的WorkerFlag。旧capacity仍用于plane地址和分配大小，不改变消费者阈值、返回epoch和单次SyncAll。没有读取的unused flag可保留旧值；任何后续新route/BS会重新枚举并清其即将读取的所有flag。

实际候选函数独立于所有compute通路，用真实C++提取循环验证：本次所有Tile/Input/Act/Worker消费者读到零，未使用line保留毒值，不同专家/fragment计数、empty、BS1→448→1与全128行集中单expert均正确；逐worker单写，无越界。分别核算实际写次数与旧capacity写次数，初始化权重/控制flag不混入。先红测，再实现，保留首错。

文件：`liquid_dispatch_fragment.hpp`新增opt-in/helper并替换初始化分支；`int4_native.py`新增bool验证/宏/env/static传播；`bench_fragment_acceptance.py`新增开关/报告；新增`test_dispatch_active_flags.py`。默认分支及trace保持原初始化，active flag不允许scalar trace。四shape编译后跑两case BS1→448→1/变路由ACLGraph，只有完整Golden通过才严格cold两load/BS1/448 ABBA/BAAB，8replay舍前三。候选同场baseline与R4跨会话参考均保存，跨会话不能证明初始化独立收益。

候选、真实C++、红绿原始输出、四shape生成源码/二进制hash、Golden、逐rank/replay、profiler、准备/A5/span审计及结论按正式路径提交/推送/bundle。仍以上传范式快照SHA04c7ed9866729a315335dd726a0076fe619cf3fc5325dd88111e63817aa8ef67为可读标准，在线revision/特定StaticKernel包要求/BS1 P99离散/78点均待验收，不以CPU模型或写流量估算声称性能收益。
