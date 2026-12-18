# GPT case3 核内打点

完成0/4场景，原始rank/call记录0/512。
范围：BS1/448 × 均衡/P90；每次图内8call，舍弃call0/1/2。
每张图按保留call的16rank最大耗时选接近P50的call，再展示该call最长rank的84个AIC/AIV lane。
标量观测含打点开销，权重提交不等于引擎忙碌时间；性能数据由独立无打点版测量。
Chrome trace含所选call全部16rank，可导入Perfetto；每rank原点独立，不声称跨rank时间对齐。

