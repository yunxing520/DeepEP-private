# 78点逐批原始证据收集约定

本地接口为`retrieve-scan78.py <variant> <case> <order> <batch>`、`finalize-scan78.py <variant> <case> <order> <batch>`。variant仅r10/r11/r2-current，case仅case3/case4，order仅abba/baab，batch为0～9。对应launch原始日志为`run-scan78-<variant>-<case>-<order>-<batch>.log`，记录目录为`source/experiments/megamoe/perf-records/20261218_SCAN78_<variant>_<case>_<order>_<batch>/`。

完成或失败通知后才能收集。日志中的SCAN78_PROFILE_BEGIN/END校验variant/case/order/batch；原始performance路径必须位于`/data03/rrh/code/improve/DeepEP-gpt/performance/goal-20261217/`。失败时保留缺少END、run.log、failure.json和实际已有样本，不要求完整后再保存。

远端收集器沿用collect-r11-validation.py的完整目录压缩方式：每rank JSON、op_summary原始CSV、每arm完整profiler独立tar.gz，console原始bytes再装gzip保留换行。记录所有static-shape.json引用的baseline/candidate二进制SHA和原始`.sources`目录/manifest。当前候选源、patch和说明从各候选检查点复制；R2-current使用当前a2e7c2e0默认四fragment候选，明确区别于早期R2二进制。扫描脚本/manifest/标准读取原始输出也进入同次Git记录。

每batch从scan-78-plan.json取得实际BS列表；每BS两load、四arm、16rank、8replay。n个BS应有2n点、128n profiler archive、1024n rank/replay准备与真跨度样本、40n保留A5组。8点batch与完整R9快速点一样是1024 archive、8192准备/真跨度、320保留A5组；最后6点batch为768 archive、6144准备/真跨度、240保留A5组。

按order核对arm真实选择：ABBA为false/true/true/false，BAAB为true/false/false/true。r10使用report.fragment并要求候选dispatch_service/dispatch_overlap真、20计算核/16服务；baseline均关闭且28/0。r11使用report.candidate，两arm均fragment/dispatch关闭，候选SIMD4/prefetch4，baseline baseline/prefetch2。r2-current使用report.candidate，候选fragment真但dispatch关闭、combine baseline/prefetch2。不能把r11的fragment=false解释为两个baseline。

selected library必须以当前arm选择baseline_library或candidate_library，核对manifest shape、flags、archived exchange.hpp SHA。检查每arm独立reference零误差、stats_match和graph_correct。用int4_operator_span.operator_spans从实际首Route start到finalCombine end，取每replay16rank最大值并丢前三；同类两arm合并10样本P50/P95，r11还单列实际Combine task duration。保存完整每rank/replay，不只保留汇总。

用原始task_time.csv沿用audit-r9-preparation.py逐组核对同stream的L2 flush→D2D→CMO→CMO activation→64KiB FlushICache→SleepClock→Route；环境三个L2地址互异、buffer_num3、buffer≥L2。保留A5原始reference/release，确认同组reference一致和跨rank skew。每轮重新记录线上权限/版本和快照SHA。低BS P99三项目标离散偏差、客户StaticKernel API包及缺失点仍待验收。

每批报告实际完成/预期点数和失败证据，生成comparison.json、raw-rank-replay、kernel-boundary/preparation/A5审计、manifest、README和acceptance。候选代码/原始性能/说明同commit，push/bundle/sync；先启动下一独立GPU批次，再CPU归档上一批，sync完成前不推进下一Git提交。所有样本仅来自已完成的进程，禁止从在运行的日志构造完成结果。
