# R17 AIC复用当前fragment激活就绪状态

本轮只在冻结R15 19/9并发内核的AIC MatmulBatch中保留当前成功确认的fragment ID。首次仍等待全部min(rows,19) ActFlag；下一同fragment列复用ready，跨fragment和跨调用重新检查。没有跨调用GM缓存，不改AIV0权重、L1三槽/FIX_S可见性、整行SwiGLU/quant、SHMEM、batch4或核分配。

依据是R16同rank内部trace：GMM2在全部SwiGLU观测完成后仍有逐列flag-loop，并有同lane重复fragment检查。插桩时间不能当成可节省时间。实际C++ prefix/Wait测试检查初次zero→ready、重复列、空expert、1→448→1规模与调用重置。11项RED后首GREEN发现4项测试缺少未激活分支的InputFlag声明；修正fixture后11通过。相关回归3失败/33通过，两个字典因新增报告字段更新，另一个是原phase fixture环境泄漏；恢复后47通过。动态源码保存新增RED后12项通过，不将两次重叠集合相加成独立59项。

隔离bisheng候选/原19/9/serial三组动态及四完整shape共15库编译通过。原始generated manifest候选5（含动态），控制4、serial4；动态控制沿用未保存临时source的默认路径，不声称其source为原件。实际编译日志、source hash、13 manifest及全部generated header SHA保留。计划、冻结输入头文件、候选完整文件和相对R15的patch一起归档。

额外核对八个完整shape对照（原19/9四套及serial四套）：与R15归档generated headers一致，原始flags仅隔离源目录的`-I.../r15-source/experiments/megamoe/csrc`→`-I.../r17-source/experiments/megamoe/csrc`不同；精确规范化这一项后flags一致，八个二进制SHA-256全部完全相同。首次对照key未区分plain-fragment与serial且未处理隔离include路径的失败原文保留，修正后通过。没有修改实际编译flags或二进制。

**未按范式验收。** 本检查点没有性能结论；Golden和冷缓存成对性能尚未归档。在线07:00读取3380004无view/revision未知，快照SHA已核对；客户StaticKernel API解释、低BS P99整数离散及full78仍待完成。失败记录同样保存，生产默认实现未替换。
