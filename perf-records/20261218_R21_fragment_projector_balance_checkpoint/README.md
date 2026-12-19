# R21 AIV1独立14/14检查点

保留cached17/11或19/9 AIC/AIV0的batch4、全局column任务、K256 producer序列、三L1/FIX发布和ready-cache；AIV1改为14个worker独立推进activation，另14个独立推进return，每组原Cursor。投影整行SwiGLU/quant和输出scale不变，GMM2每fragment仅首次等待min(rows,14)激活发布。28-line flag分配、清零join和SHMEM不变。默认selector0与冻结source完全一致。

17 RED→首次GREEN15通过/2新增调度夹具编译失败（误带GMM常量，替换还命中stdout标签）；首次实际8个静态generated source与10个C++及时保存。首次证据保存glob误计pytest current别名为10源，过滤symlink后8源核对，原失败与额外副本保留。修正夹具后17全部通过；首次全回归102通过/2旧report预期缺新增默认0字段，补全后完整104项一次回归通过，全部原始stdout保留。另有工具生成首次路径替换误命中CLI flag，源与原失败均保留。

五组动态+四full-shape共25 bisheng库，24个manifest、80 header SHA核对；14个同core cached控制与serial控制和R19源/规范化flags/binary SHA完全一致。所有代码patch、原始测试与编译stdout同提交保存。

R19 pooled core17相对同core与serial均回退，本候选保持两AIV1 phase独立并行，仅解耦worker配额。尚无R21 Golden或性能数字，**未按范式验收。** 在线revision、客户StaticKernel API、低BS P99整数偏差及full78待完成，生产默认未替换，不声称dispatch/dequant掩盖。
