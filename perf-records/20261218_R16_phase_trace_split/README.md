# R16 split内部时间线诊断

实际 {'points': 8, 'header_groups': 1024, 'retained_rank_replay': 640, 'accuracy_files': 128, 'a5': 40, 'figures': 4}，预期 {'points': 8, 'header_groups': 1024, 'retained_rank_replay': 640, 'accuracy_files': 128, 'a5': 40, 'figures': 4}，事件总数 3196528，完整=True，失败=0。
各rank/replay lane header在严格解码前落盘，84lane/version/count/overflow与全部interval重新核对；split事件phase与物理19/9组匹配。只对同rank不同fragment计算union overlap，保留最后5次640组样本。4张真实BS448流水图各选该点kernel观测窗口最长的一个rank/replay7，原始cycles、独立rank origin和Chrome均保留。

Scalar observation envelope不是engine busy时间，weight submit不是AIV利用率，AIC包含L1等待。插桩会扰动时间，不用本诊断数字判断速度；无插桩性能以R15两个独立pair为准。本trace是动态入口且未混NPU profiler，同stream冷准备由capture源码和runtime metadata证明，不伪称有本轮原始task-time审计。正确性按每arm独立integer reference和graph检查。

**未按范式验收。** 在线revision、客户StaticKernel特定API、低BS P99整数离散和full78未完成。两variant分别归档，不跨rank对齐时钟、不跨轮混算收益。

## 下一轮的观测依据

4张原始BS448流水图已逐张检查，19/9边界、84条lane、独立rank时钟和真实阶段事件均保留。BS448的GMM2结束接近kernel窗口尾部，return最终尾部较短；不据此将14/14 AIV1独立分组认定为改善方案。

新增`ready-wait-analysis.json`只分析每点5个真实诊断critical rank/replay：在全部SwiGLU观测完成之后，GMM2仍执行逐column的ActFlag检查。最慢lane的这些晚期flag-loop累计时间中位数为case3均衡42.896µs/P99 102.658µs、case4均衡38.395µs/P99 113.570µs。同lane重复检查相同fragment的事件也保留。计时包含scalar检查与插桩，不能等同于可节省时间；该结果支持下一轮只尝试“每个AIC对当前fragment成功读取激活flags之后，后续同fragment列复用本次ready状态”，保持19/9并发分组、全部首次依赖和既有FIX/L1生命周期。

另外保存已验证R15路由的静态工作计数：19/9 AIV1分组的BS448 P99最热rank，单return worker最多702～703行，activation worker349～362行。14/14仅作为未实现假设；行数不是耗时，本诊断优先处理GMM2重复flag检查。

## 内部scalar观测的结束位置

每个replay只在本次诊断内选择观测kernel窗口最长的rank，再对replay3..7取中位数。阶段结束位置以该rank自己的最早kernel timer起点为零；不跨rank对齐时钟。这些是插桩scalar观测，不能用来与无插桩性能或另一variant比较速度。

|case|BS|load|窗口 µs|GMM1结束 µs|SwiGLU结束 µs|GMM2结束 µs|return结束 µs|不同fragment GMM1/GMM2交集 µs|
|---|---:|---|---:|---:|---:|---:|---:|---:|
|case3|1|balanced|87.593|72.389|76.621|83.310|87.383|11.652|
|case3|1|p99|60.847|43.369|48.424|56.971|60.820|3.861|
|case3|448|balanced|386.217|208.886|222.969|371.970|386.090|48.266|
|case3|448|p99|662.127|409.884|418.208|656.058|661.994|91.150|
|case4|1|balanced|115.272|100.009|104.328|110.978|115.155|20.449|
|case4|1|p99|86.653|68.368|73.076|82.424|86.512|15.966|
|case4|448|balanced|516.486|386.960|397.281|506.585|516.251|208.479|
|case4|448|p99|876.388|611.443|618.034|871.506|876.190|264.994|
