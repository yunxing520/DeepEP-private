# R18 17/11分组候选检查点

本轮相对R17 cached19/9仅在phase变体之后/ready变体之前严格替换两个constexpr常量为17/11。原28总核、三L1槽、60-line容量flag、完整K256、整行SwiGLU/quant、SHMEM和调用join不变。实际AIC/AIV任务与projector stride随组数变化；默认19不添加generator input或flags，保留R17库身份。runtime/static选择与逐arm/环境actual group及baseline cache都记录。

15项RED后首GREEN13通过/2失败，独立oracle漏掉19U后缀，原失败完整保留；修复后15通过，两case实际C++任务/producer sequence/projector行与flags消费者检查覆盖空expert、1/18/19/20/255/256/257及1→57344→1。相关55项首跑53通过/2报告字段预期失败，更新新增核数/cache字段后55通过，不把重叠harness当额外独立证据。

动态及四完整shape三组共15 bisheng库通过。原manifest候选5、cached19/9控制5（含动态）、serial4；46个generated header SHA核对。九个对照与R17源码及flags精确include目录规范化后相同，二进制SHA相同9/9。候选完整源码、相对R17 patch、冻结头文件、实际编译输出及raw失败同次保存。

启动性能前发现准备脚本全局cache目录替换误改ready-cache CLI，未进入性能执行；限定完整cache路径替换后修复，仅上传启动脚本，399 runtime文件SHA复核，kernel未改/未重编。原错误脚本保留。第一次归档失败C++时pytest已删除旧临时目录，保存失败原文并标原C++不可用，原CPU stdout始终完整保留，不声称重建源码为原件。

**未按范式验收。** 本检查点尚无Golden或性能结论。在线revision未知，快照SHA核对；客户StaticKernel API解释、低BS P99整数离散和full78未完成。下一步Golden及两个独立冷缓存pair；生产默认未替换。
