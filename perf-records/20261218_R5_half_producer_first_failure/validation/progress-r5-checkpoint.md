<!-- gpt-goal-overlap-1217 -->
### GPT 跨阶段并行专项（持续到 2026-12-18 11:00）

R3 已将 SHMEM dispatch/gather 接入 fragment MIX。AIV0不等输入先展开K256，AIC等待当前fragment输入，AIV1推进发送/gather/SwiGLU/返回；独立trace观察到16rank的dispatch WQE提交与实际展开有交集，但不代表网络利用率。四shape和两case Golden通过；BS448均衡case3回退31.93%/33.26%、case4回退29.27%/29.34%，P99回退case3 21.32%/22.30%、case4 18.01%/18.75%，失败证据已推送46594d2。

R4改为8-row连续gather，同源且同128-row packet才合并DMA，gather先于Projector队列预留UB/事件。四shape、Golden1/448/1、ABBA/BAAB两case两load两BS通过；1024profile归档、8192rank/replay算子/准备流程、320保留A5组完整记录，max skew0.001µs。BS448均衡case3回退25.39%/25.99%、case4回退30.52%/30.57%，P99回退case3 24.52%/24.23%、case4 24.84%/24.40%，BS1亦全回退。真实Route到finalCombine的16rank最大span、丢前三后P50；正数为回退。完整失败记录已提交推送3b486658，远端已核对干净同步。

R5候选已实现双AIV各K128，Cube恢复双PeerFlag。AIV1权重cursor独立于投影cursor，每次一个quantum，先非阻塞检查当前fragment的全部InputFlag/ActFlag，再提交半tile返回通信循环；首版没有GM credit，L1硬件empty等待仍存在，只依赖已生产且已检查就绪的本核较早任务，实际等待气泡尚待trace。producer99328B+Projector106560B+gather32800B共238688B，同TPipe在TQue前预留四类事件，使用真实TBuf地址，双方独立drain。

29项相关CPU回归通过；直接提取实际C++ Cursor/WeightCursor编译执行，两个shape18组路由共50,787个Kgroup任务与oracle一致；四shape隔离bisheng编译通过。候选已同步NPU主工作树，两case Golden1/448/1正在运行，尚无本轮NPU性能结论。检查点代码/原始编译/红绿测试/设计/未完成项已提交推送26e1fd32，本地bundle已保存。Golden后按同stream冷cache/64KiB NOP/A5、ABBA/BAAB8replay两load两BS做真span复验，失败亦记录。

小metadata SHMEM peer-pointer MTE方案作为独立R6预研，ryan参考faca048f：保持原握手，counts与packet base经MTE3完成后再发布序号，不混入R5。模型覆盖单写者、32B对齐、空边和BS收缩/增长。78点看板已拆10批，每批≤8点，尚未执行。

MARLIN/QQQ/QServe、cannbot和CostModel用于设计，950DT模型不冒充950PR校准预测。当前“未按范式验收”：快照SHA256 04c7ed9866729a315335dd726a0076fe619cf3fc5325dd88111e63817aa8ef67重新读取；在线3380004无权限，revision未知。官方op_compiler已在独立目录补齐decorator/scipy/attrs/absl/tqdm后恢复--help，不改benchmark环境；其单算子API包流程与直接launch固定shape自定义二进制的适用关系正核对。BS1 P99离散、78点扫描和本轮NPU证据待完成。
<!-- /gpt-goal-overlap-1217 -->
