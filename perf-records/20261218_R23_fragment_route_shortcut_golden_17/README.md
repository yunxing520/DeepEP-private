# R23 两case BS1→448→1 Golden

独立CPU参考、每rank完整输出hash、ACLGraph replay原始日志保留。核对96/96个rank报告，失败=0；四full-shape候选manifest、16个generated header SHA核对。候选batch4，28 AIC分为GMM1 17核/GMM2 11核，AIV0对应分组，按当前rank稳定slot占比选择plain28或cached17/11，AIV1随所选组推进activation/return、原K256权重流水，AIC首次确认后复用当前fragment就绪状态，没有额外预取。

**未按范式验收。** 本记录判断正确性，两个pair冷缓存性能尚未执行；在线revision/客户StaticKernel/P99离散/full78待完成。原始日志、patch和标准字节保留，diff --check排除原件。
