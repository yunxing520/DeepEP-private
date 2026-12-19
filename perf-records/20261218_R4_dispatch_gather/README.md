# R4：8-row 连续 gather 冷缓存复验

在 R3 dispatch MIX 基础上，worker 按8-row stripe分工，仅在映射连续、同源且同128-row packet时合并 Q/scale DMA。case4 gather UB32800B在Projector队列前申请，同TPipe保留手工MTE2/MTE3事件；MTE3_S保护bank复用与ready发布。AIC等候的空worker仍发布InputFlag。1-row编译选项保留R3行为，8-row选项在full-shape生成及缓存身份中传播，禁止与scalar trace混用。

12项CPU相关回归、四套fixed-shape编译、两case EP16 Golden BS1/448/1通过。四场profile会话覆盖均衡/P99和两快速点，保留0..7逐rank/replay；每replay取16rank最大true span，舍弃前三，同类两arm合并十样本P50。正数为回退。**未按范式验收；固定shape二进制不冒充官方StaticKernel工具流程。**

|case|BS|负载|ABBA 基线/候选 µs|变化|BAAB 基线/候选 µs|变化|
|---|---:|---|---:|---:|---:|---:|
|case3|1|balanced|168.750/217.981|+29.17%|159.926/209.796|+31.18%|
|case3|1|p99|201.980/225.853|+11.82%|191.919/216.217|+12.66%|
|case3|448|balanced|643.548/806.938|+25.39%|625.053/787.532|+25.99%|
|case3|448|p99|991.935/1235.111|+24.52%|976.873/1213.535|+24.23%|
|case4|1|balanced|199.594/240.532|+20.51%|188.214/231.555|+23.03%|
|case4|1|p99|236.153/267.188|+13.14%|228.583/261.356|+14.34%|
|case4|448|balanced|816.513/1065.713|+30.52%|798.916/1043.108|+30.57%|
|case4|448|p99|1212.837/1514.101|+24.84%|1200.694/1493.706|+24.40%|

comparison.json附R3跨会话同口径对照，包含原值和基线归一比；并非同会话R3/R4直接AB。原始profiler archive、task span、精度、接收统计、二进制/生成源码hash、A5 release和准备任务证据全部保留。知识库依据复用R3记录中减少逐行MTE/scalar提交规则，A5/950PR使用真实测量，950DT模型不提供校准预测。扩大unittest通配加载旧pytest模块时失败，证据保留；12项相关测试单独通过。

快照于01:31:32 +08:00重新读取，SHA256 04c7ed9866729a315335dd726a0076fe619cf3fc5325dd88111e63817aa8ef67；在线版仍无权限3380004，revision未知。官方StaticKernel、BS1 P99整数离散、78点看板以及下一轮AIV1有界半K128生产者仍待完成。
