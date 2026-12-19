# 双AIV半K独立流水诊断

本轮量化dispatch提交与实际反量化完成区间，以及不同fragment的GMM1/SwiGLU/GMM2标量观察交集。每个rank使用自身cycle，8replay丢前三；所有原始lane解码结果、逐replay事件、末次Chrome trace和精度证据保留。

|case|BS|load|保留rank/replay|dispatch/decode P50 µs|GMM1/SwiGLU P50 µs|GMM2/SwiGLU P50 µs|GMM1/GMM2 P50 µs|
|---|---:|---|---:|---:|---:|---:|---:|

完成0/1024 rank/replay、失败64。**未按范式验收。** 动态插桩改变时序，数值不作为正常性能收益或引擎利用率。
