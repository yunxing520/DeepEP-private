# R18 cached17/11 与同场串行基线

两个case、BS1/448、均衡/P99、ABBA/BAAB独立验证。正数表示R18回退；不跨轮混算。

|case|order|BS|load|跨度P50变化|
|---|---|---:|---|---:|
|case4|abba|1|balanced|-1.22%|
|case4|abba|1|p99|-9.11%|
|case4|abba|448|balanced|-0.25%|
|case4|abba|448|p99|-6.89%|
|case4|baab|1|balanced|+1.35%|
|case4|baab|1|p99|-8.12%|
|case4|baab|448|balanced|+0.35%|
|case4|baab|448|p99|-6.56%|
|case3|abba|1|balanced|+2.01%|
|case3|abba|1|p99|-7.09%|
|case3|abba|448|balanced|+1.55%|
|case3|abba|448|p99|-8.25%|
|case3|baab|1|balanced|+3.79%|
|case3|baab|1|p99|-6.26%|
|case3|baab|448|balanced|+1.62%|
|case3|baab|448|p99|-7.54%|

320条实际最慢rank任务分解见validation；每个arm/replay选择其实际最大span rank，分量中位数不能相加成总跨度，不据此推断内部engine利用率。

同场R17 control收益及本串行对照分别保留；CPU ownership工作计数不作为延迟预测。NPU测量期间只并行CPU-only R11固定shape库预编译。

**未按范式验收。** 在线revision、客户StaticKernel API解释、低BS P99整数偏差及full78仍待完成。生产默认未替换。
