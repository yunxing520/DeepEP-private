# R23 稳定ends首slot快速判定

R22完整扫描控制冻结；B显式fragment_route_shortcut读取last total与first rows，合法稳定单调ends下首slot达到40%直接split，否则保留原完整UseSplit。所有MIX worker独立新读，不读load标签、不缓存历史；数学、双分支调度、单Projector UB、原初始化join/drain、三L1权重和SHMEM字节不变。默认关闭。均衡路径多两次GM读取可能回退，未把读取减少当作收益。

9 RED→9 GREEN，完整必要回归59通过。实际C++执行20000有效分布、首/非首热点、40%阈值、64位、1→57344→1与同一数组换路由，逐点等价且read计数严格。动态+四完整shape/env/CLI/独立MIX诊断均覆盖。13次bisheng编译、12generated manifests、37 header SHA；6控制与冻结R22原headers/规范化flags/binary SHA一致。原始CPU输出和生成C++保留。

NPU Golden、独立实际MIX换路由和与R22同场16点冷准备测量未执行。在线revision、客户StaticKernel特定API、低BS P99整数离散及全78点未完成，**未按范式验收**；生产默认未替换。
