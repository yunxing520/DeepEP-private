# R16 plain内部时间线诊断

实际 {'points': 8, 'header_groups': 1024, 'retained_rank_replay': 640, 'accuracy_files': 128, 'a5': 40, 'figures': 4}，预期 {'points': 8, 'header_groups': 1024, 'retained_rank_replay': 640, 'accuracy_files': 128, 'a5': 40, 'figures': 4}，事件总数 3999808，完整=True，失败=0。
各rank/replay lane header在严格解码前落盘，84lane/version/count/overflow与全部interval重新核对；split事件phase与物理19/9组匹配。只对同rank不同fragment计算union overlap，保留最后5次640组样本。4张真实BS448流水图各选该点kernel观测窗口最长的一个rank/replay7，原始cycles、独立rank origin和Chrome均保留。

Scalar observation envelope不是engine busy时间，weight submit不是AIV利用率，AIC包含L1等待。插桩会扰动时间，不用本诊断数字判断速度；无插桩性能以R15两个独立pair为准。本trace是动态入口且未混NPU profiler，同stream冷准备由capture源码和runtime metadata证明，不伪称有本轮原始task-time审计。正确性按每arm独立integer reference和graph检查。

**未按范式验收。** 在线revision、客户StaticKernel特定API、低BS P99整数离散和full78未完成。两variant分别归档，不跨rank对齐时钟、不跨轮混算收益。

## 观测核对

4张原始BS448流水图已逐张检查，84lane没有19/9分界，AIC/AIV0逐批交替GMM1/GMM2、AIV1的SwiGLU/return事件均保存。完整8点、640保留rank/replay和3999808事件通过原始header、interval与二进制来源审计。

新增`ready-wait-analysis.json`统计每点5个本轮critical rank/replay：本plain调度没有同lane重复检查同fragment的事件，BS448在全部SwiGLU观测结束后最慢lane的ActFlag-loop累计中位数为case3均衡4.842µs/P99 4.715µs、case4均衡8.879µs/P99 7.552µs。这里只说明本调度的事件分布；不与split诊断混算性能或引擎利用率。R17的cache候选及其冷缓存性能必须独立验证。

## 内部scalar观测的结束位置

每个replay只在本次诊断内选择观测kernel窗口最长的rank，再对replay3..7取中位数。阶段结束位置以该rank自己的最早kernel timer起点为零；不跨rank对齐时钟。这些是插桩scalar观测，不能用来与无插桩性能或另一variant比较速度。

|case|BS|load|窗口 µs|GMM1结束 µs|SwiGLU结束 µs|GMM2结束 µs|return结束 µs|不同fragment GMM1/GMM2交集 µs|
|---|---:|---|---:|---:|---:|---:|---:|---:|
|case3|1|balanced|97.188|57.734|64.189|76.974|97.163|3.435|
|case3|1|p99|72.633|46.298|51.949|58.057|72.535|7.551|
|case3|448|balanced|335.485|245.817|289.226|299.464|335.459|43.988|
|case3|448|p99|568.286|501.160|535.687|546.642|568.260|127.812|
|case4|1|balanced|122.614|78.464|83.208|103.520|122.586|12.502|
|case4|1|p99|103.011|58.403|67.282|84.999|102.913|7.454|
|case4|448|balanced|488.711|426.999|447.380|465.437|488.683|97.425|
|case4|448|p99|746.607|704.998|716.876|729.292|746.582|238.430|
