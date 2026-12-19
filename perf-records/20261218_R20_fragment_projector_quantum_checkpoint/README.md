# R20 pooled AIV1 单fragment交替检查点

保留R19 cached17/11或19/9 AIC/AIV0 batch4独立分组，只将28 AIV1的activation batch n/return batch n−1改为activation fragment n/return fragment n−1及最后return。每次投影Batch.count=1，Fragment由原Cursor复制；原Matmul task/producer序列、整行SwiGLU/quant、28-worker行归属与激活flag消费者、三L1/FIX和SHMEM不改。默认quantum4 source/flags保持R19。

17 RED缺少选择器→首次GREEN13通过/4静态测试误用动态header预期→固定shape入口/capacity预期修正后17通过；四实际候选及四控制generated source和实际C++调度文件及时保留。首次保留脚本匹配名过长得到0，按实际pytest-58路径修正后完整8源保留，原GREEN stdout保留。首次相关回归102通过/2旧report预期漏新增quantum字段，补全默认4元数据预期后全部104项一次回归通过，包含17新项，不相加成121。

五组动态+四full-shape共25 bisheng库，原manifest24、80 header SHA核对。14个同core pooled quantum4及串行控制与R19生成source/规范化flags/binary SHA完全一致；代码patch与所有原始失败、编译输出同提交保存。

R19 core17 pooled原方案已16点全部回退7.82%～20.53%；本候选尝试更细AIV1交替，但尚无Golden/性能结果。**未按范式验收。** 在线revision、客户StaticKernel API、P99整数离散及full78待完成，生产默认未替换。
