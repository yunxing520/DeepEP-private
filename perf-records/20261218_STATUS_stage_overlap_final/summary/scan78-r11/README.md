# R11 已测78点覆盖：96/624 point/order

只列完整审计且Git已跟踪的测量；ABBA/BAAB各自同场比较，缺失不插值。每replay取16rank真实Route→finalCombine最大跨度、丢前三、合并同类两arm10样本。正数回退；局部Combine改善不可替代总跨度。

|case|order|load|已测BS数/78|
|---|---|---|---:|
|case3|abba|balanced|24/78|
|case3|abba|p99|24/78|
|case3|baab|balanced|0/78|
|case3|baab|p99|0/78|
|case4|abba|balanced|24/78|
|case4|abba|p99|24/78|
|case4|baab|balanced|0/78|
|case4|baab|p99|0/78|

已测点改善=65，回退=31；全部已测样本、原始记录路径和commit见samples.csv/summary.json。

**未按范式验收。** 在线revision、客户StaticKernel特定API、P99整数离散及未测点各自保留；CPU预编译和早期快速BS点不补齐本扫描。
