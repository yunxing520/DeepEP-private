# 20261218_R7B_completed_credit_checkpoint

R7B在R7 credit预取隔离候选中增加真实MTE1完成依赖，再发布sequence+1。CANN9.2不提供MTE1_S；首次源码/编译失败已原样保留，修正为MTE1_MTE2(3)→MTE2_S(3)，原ring事件仅占0～2。实际C++提取4096异步消费group验证传递依赖，禁用prefetch无额外同步或GM store；108组合277020权重任务及35项相关CPU回归通过。宽泛unittest缺pytest导入失败保留，现有venv的相关35项通过。这只验证静态缺口，不声称已定位R7 case3 graph 507011根因。

35项相关CPU检查、4个隔离bisheng二进制通过。候选完整差异、文件SHA、红绿/编译原始输出、生成源码/二进制hash和运行脚本已保存。正常主工作树未应用这些候选，未测硬件性能。

**未按范式验收。** 尚待：隔离case3/case4完整Golden1→448→1及变路由ACLGraph；严格冷缓存两load BS1/448 ABBA/BAAB；实际NPU同步收益/代价；在线revision/StaticKernel特定流程/BS1 P99/78点。快照SHA-256 04c7ed9866729a315335dd726a0076fe619cf3fc5325dd88111e63817aa8ef67；在线revision未知，原始在线读取输出随本轮保留。
