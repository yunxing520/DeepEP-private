# R19 共享AIV1 projector检查点

在冻结R18 source生成后保留cached17/11或cached19/9 AIC/AIV0分组，将AIV1 projector单独扩为28核双Cursor交替activation batch n、return batch n−1及最后一次return。两phase projector stride28，GMM2首次等待全部min(rows,28) ActFlag后复用R17当前fragment成功就绪缓存；Matmul任务/producer序列、K256数学、三L1/FIX、完整行量化、60-line flags和SHMEM不改。默认pool=false不添加新generator或flag，缓存身份保持。

17 RED后首GREEN15通过/2实际调度C++编译失败，测试把stdout中SCHEDULE字样当占位符替换；原失败C++两份已即时保留，按独立整行占位符修复后17通过。全部87项一次回归通过（含17项，不相加成104）。实际C++检查两case×两core组的原AIC/AIV0任务与序列、28-worker每行code/scale唯一写和ActFlag消费者，及全部AIV1批次/最终return顺序；empty/1/18/19/20/255/256/257和1→57344→1覆盖。

五组动态加四完整shape共25 bisheng库。原manifest pool17/pool19/control17/control19各5，serial4，80 header SHA核对；14个控制与R18原source/flags精确include路径规范化后相同，binary SHA相同14/14。候选完整文件、相对R18 patch、冻结headers、实际compiler输出及全部原始失败同提交归档。

**未按范式验收。** 本检查点没有Golden/性能结论，两core候选必须分别测，不跨pair或core选择混算。在线revision、客户StaticKernel API、低BS P99离散、full78待完成；生产默认未替换。
