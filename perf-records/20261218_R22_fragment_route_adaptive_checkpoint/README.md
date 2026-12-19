# R22 按当前rank slot分布选择原plain28/cached17-11

最高slot占比至少40%时使用R18原cached17/11，否则原plain28，64位total/max在每次入口从稳定ends读取，所有MIX worker相同判定；不读load标签、不缓存历史路由、不增加host同步。只允许显式启用cached17/11 batch4、无dispatch overlap。串行Matmul字节一致，split ready-cache原范围，Projector只有一份UB，原数学、flags清零join/三L1 producer/FIX发布/drain/SHMEM保留。默认关闭维持生产默认与控制身份。依据R18真实P99八点同场改善及balanced六点回退，归档路由仅支持CPU分支预测，不代表NPU收益。

15 RED，首轮6个夹具失败/9通过：Cube stub误按全局sequence计算K-group；复用旧投影oracle不认识新增bool模板。修正测试shim，候选数学不变。最终16个新测试通过，真实AIC/AIV0双调度、两Projector行/flag/消费者、阈值/空输入/64位/换路由/1-57344-1均执行。第一次回归52通过/2旧report预期少新增默认字段，补齐后70项完整回归通过。失败C++、生成source、全stdout保留。独立MIX诊断库在实际条件分支记录28 AIC+56 AIV选择与边界guard，正常性能库无写入。

21 bisheng库、19manifest/64 header SHA；13控制与原版headers/规范化flags/binary SHA完全一致。动态及四完整shape候选与诊断编译齐全。NPU Golden、分支诊断及两个同场性能pair尚未运行；**未按范式验收。** 在线revision、客户StaticKernel API、P99整数离散及full78待完成，生产默认未替换。

首次身份审计没有在control key中区分batch2，plain28匹配到两库而失败；补入真实编译flag后13个控制逐项唯一匹配，headers、规范化flags与binary SHA全部一致。首次脚本和错误stdout均保留，未重新编译或重复NPU测量。
