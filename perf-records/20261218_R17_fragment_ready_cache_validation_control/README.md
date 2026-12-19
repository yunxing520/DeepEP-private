# R17 就绪状态缓存冷缓存快测：control

相对同场原19/9对照，BS448八点总跨度全部改善2.47%～4.42%；BS1四个ABBA点改善0.08%～0.45%，四个BAAB点回退0.13%～1.35%。不将其认定为全场景改善版本，串行基线对照尚未测量。

320条真实critical rank/replay的profiler任务分解已保存，BS448改善主要来自计算段，dispatch与return变化较小。分量中位数不能相加成总跨度，也不跨轮混算收益。本地整理脚本首次UTF-8读取失败的原文件和错误日志保留，显式编码后完成审计，设备测量未重跑。

本轮A为同场原19/9分组fragment，ready cache关闭，B为原19/9分组加AIC当前fragment就绪缓存。两个pair独立审计，不能跨轮混算。候选维持28 AIC及AIV0 K256/AIV1 SwiGLU/return、三slot L1、原SHMEM与flag协议，kernel唯一变化为AIC首次成功确认全部激活flags后复用当前fragment就绪状态，19/9核划分和AIV原流水不变，不混额外权重预取。dispatch单独执行，最终Combine baseline/prefetch2；计算反量化仍在被测调用内。只报告本轮真实Route→finalCombine跨度，16rank逐replay取最大值，舍弃前三，同类两arm合并10样本P50/P95。正数为回退。

|case|BS|load|order|基线P50 µs|R17就绪缓存 P50 µs|变化|
|---|---:|---|---|---:|---:|---:|
|case4|1|balanced|abba|192.923|192.411|-0.27%|
|case4|1|p99|abba|205.987|205.831|-0.08%|
|case4|448|balanced|abba|854.301|819.982|-4.02%|
|case4|448|p99|abba|1272.667|1239.902|-2.57%|
|case4|1|balanced|baab|191.487|192.180|+0.36%|
|case4|1|p99|baab|204.750|205.022|+0.13%|
|case4|448|balanced|baab|852.716|818.064|-4.06%|
|case4|448|p99|baab|1270.272|1238.909|-2.47%|
|case3|1|balanced|abba|163.563|162.820|-0.45%|
|case3|1|p99|abba|180.737|179.918|-0.45%|
|case3|448|balanced|abba|716.157|688.787|-3.82%|
|case3|448|p99|abba|1045.345|1000.139|-4.32%|
|case3|1|balanced|baab|162.259|164.451|+1.35%|
|case3|1|p99|baab|177.940|178.636|+0.39%|
|case3|448|balanced|baab|715.176|685.507|-4.15%|
|case3|448|p99|baab|1037.516|991.649|-4.42%|

实际={'points': 16, 'golden': 96, 'profiler': 1024, 'rank_replay': 8192, 'preparation': 8192, 'a5': 320}，证据齐全=True，失败=0。**未按范式验收。** 在线revision、客户StaticKernel解释、P99整数离散和全78点尚待完成；CPU/编译/Golden不代替性能验收。原始日志、patch、标准字节保留；diff --check排除原件。
