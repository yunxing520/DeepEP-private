# 20261218_R11_combine_prefetch_checkpoint

R11隔离改变固定形状串行URMA路径的最终Combine，不混入stage/dispatch候选。复用既有SIMD4 ordered BF16寄存器数学，新增4个VECIN队列项与4套meta，预装最多四行，每次消费后补下一个token；两个VECOUT继续按自身MTE3生命周期归还。完整UB为36*width，H4096时144KiB，低于248KiB。SHMEM UDMA QP0 PUT/Quiet、epoch、本地/远端路由、TopK顺序和逐贡献BF16舍入位置保留。真实生成的LoadContributions/LiquidCombine C++执行FIFO、1→448→1、无效slot、本地/远端、列唯一写和BF16 bit oracle；既有SIMD4 oracle与固定shape回归共35项通过。首次测试路径/AST比较次数与C++拼接错误原样保留，修正后通过；AST兼容修正仅改Python验证条件，设备生成源码不变。动态加四完整shape bisheng编译通过，四固定shape原始generated source和五binary hash保留；动态临时source未保存，不冒充原始编译源码。候选/Golden/固定shape/benchmark参数已一致传递，远端7个runtime文件SHA核对通过；R9测量仍在运行，R11 NPU Golden/性能未启动，无收益结论。

35项相关CPU检查、5个隔离bisheng二进制通过。候选完整差异、文件SHA、红绿/编译原始输出、生成源码/二进制hash和运行脚本已保存。正常主工作树未应用这些候选，未测硬件性能。

**未按范式验收。** 尚待：隔离两case BS1→448→1/变路由ACLGraph Golden；严格冷缓存两load BS1/448 ABBA/BAAB原始逐rank/replay；真实Route→finalCombine与单Combine task性能；在线revision/StaticKernel特定API包/BS1 P99/78点。快照SHA-256 04c7ed9866729a315335dd726a0076fe619cf3fc5325dd88111e63817aa8ef67；在线revision未知，原始在线读取输出随本轮保留。


运行收集器已补齐并通过语法检查：以candidate字段区分真实选择，逐rank核对selected binary的shape/flags/generated source SHA，分别计算总Route→finalCombine跨度与Combine task时长，保留所有原始rank/replay/profiler。78点按独立case/order/batch进程准备，先ABBA全覆盖再BAAB；均尚未执行。进展只更新GPT标记段，其他实现段落与表格不变。NPU Golden/性能仍待执行，未按范式验收。
