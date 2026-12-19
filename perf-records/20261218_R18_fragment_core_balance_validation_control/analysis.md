# R18 同场cached19/9→cached17/11

16点完整，1024原始profiler、8192真实span/准备、320保留A5组与96 Golden rank全部核对，无审计缺项。BS448八点改善1.78%～10.53%，其中P99 case3 -10.53%/-10.47%，case4 -9.87%/-9.17%。BS1 case4 P99回退1.73%/0.93%，case3均衡BAAB回退0.16%，其余五点改善0.08%～2.05%；不认定全场景改善。

320条实际最慢rank任务分解：case3 BS448计算段约351～353µs→301～302µs（均衡），622µs→514～517µs（P99）；case4约470～471µs→457～458µs（均衡），837～843µs→722～724µs（P99）。dispatch和return相对稳定；分量中位数不能相加成总跨度，不据此推断内部engine利用率。

host ownership模型只读取归档R17 routes并统计全局column模17/19与projector行步长的实际任务：GMM2/return单核工作下降，同时GMM1单核工作增加。padded rows仅工作计数，不是校准延迟预测。真实性能结论仅来自本轮同场profile，不跨轮混算。

R18串行pair正在独立运行；不把本轮对R17收益等同于优于串行。NPU timing期间另有CPU-only固定shape库预编译，未并行执行其他NPU测量。全部本轮同stream准备与A5原始证据通过核对。

**未按范式验收。** 在线revision/客户StaticKernel API/低BS P99离散/full78待完成，生产默认未替换。
