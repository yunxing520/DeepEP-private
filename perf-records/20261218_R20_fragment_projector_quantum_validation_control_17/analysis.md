# R20 pooled AIV1，control，AIC 17/11

A/B以本轮同场实际完整跨度比较，每replay取16rank最大、弃前三、同类两arm合并10样本。正数表示回退。

|case|order|BS|load|跨度P50变化|
|---|---|---:|---|---:|
|case4|abba|1|balanced|-13.78%|
|case4|abba|1|p99|-9.08%|
|case4|abba|448|balanced|+9.62%|
|case4|abba|448|p99|+12.65%|
|case4|baab|1|balanced|-11.64%|
|case4|baab|1|p99|-8.76%|
|case4|baab|448|balanced|+6.52%|
|case4|baab|448|p99|+12.10%|
|case3|abba|1|balanced|-9.79%|
|case3|abba|1|p99|-4.35%|
|case3|abba|448|balanced|+9.08%|
|case3|abba|448|p99|+6.94%|
|case3|baab|1|balanced|-9.12%|
|case3|baab|1|p99|-4.29%|
|case3|baab|448|balanced|+8.44%|
|case3|baab|448|p99|+11.35%|

原始关键rank任务分解保留全部320样本；分量中位数不可相加，不从单算子任务持续时间推断内部AIC/AIV利用率。

cached同core对照及串行对照各自独立，core17/19分别核对；不将不同轮测得的P50混合。共享28 AIV1投影器按单fragment activation n/return n−1顺序，保留AIC/AIV0 batch4，AIC/AIV0独立phase组。当前实验仍单独dispatch，未声称掩盖dispatch与权重反量化。

本轮证据齐全=True，失败=0。**未按范式验收。** 在线revision、客户StaticKernel API、低BS P99整数偏差及full78待完成，生产默认未替换。
