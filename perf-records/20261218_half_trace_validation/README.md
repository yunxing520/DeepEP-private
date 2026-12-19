# 双AIV半K独立流水诊断

本轮量化dispatch提交与实际反量化完成区间，以及不同fragment的GMM1/SwiGLU/GMM2标量观察交集。每个rank使用自身cycle，8replay丢前三；所有原始lane解码结果、逐replay事件、末次Chrome trace和精度证据保留。

|case|BS|load|保留rank/replay|dispatch/decode P50 µs|GMM1/SwiGLU P50 µs|GMM2/SwiGLU P50 µs|GMM1/GMM2 P50 µs|
|---|---:|---|---:|---:|---:|---:|---:|
|case3|1|balanced|80|0.000|7.386|1.358|2.966|
|case3|1|p99|80|0.000|4.374|0.882|3.782|
|case3|448|balanced|80|1.934|334.115|156.000|117.401|
|case3|448|p99|80|2.915|198.895|114.430|69.424|
|case4|1|balanced|80|0.000|7.970|3.003|3.783|
|case4|1|p99|80|0.000|4.369|1.285|7.519|
|case4|448|balanced|80|2.013|366.563|339.362|236.024|
|case4|448|p99|80|2.764|293.982|204.448|210.785|

完成1024/1024 rank/replay、失败0。**未按范式验收。** 动态插桩改变时序，数值不作为正常性能收益或引擎利用率。


每rank完整原始JSON、逐replay事件、末次Chrome trace、精度、环境、ACLGraph及A5端点装入对应rank_XX.tar.gz。1024条原始replay文件的SHA-256在压缩后逐项核验一致；rank-replay-audit.json同时记录归档路径和member名。原始console和两case run.log另外gzip保存，首次失败原始完整证据也保留。
