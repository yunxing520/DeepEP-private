# R24 当前活跃 flag 前缀清零

A 为冻结 R23 adaptive/shortcut，B 仅清零当前已用 flag 前缀。分配与 ActFlag 偏移保持原样，大负载回到原完整循环。候选保存在 validation/candidate，生产源码尚未启用。

|模型|BS|负载|R23 P50 µs|R24 P50 µs|耗时变化|
|---|---:|---|---:|---:|---:|

证据完整=False，实际={'points': 0, 'profiler': 32, 'rank_replay': 128, 'preparation': 128, 'a5': 5}，期望={'points': 2, 'profiler': 128, 'rank_replay': 1024, 'preparation': 1024, 'a5': 40}，失败=19。Route→Combine 逐 replay 取16 rank最大，丢弃前三；ABBA每种arm合并10样本P50/P95，负数表示耗时下降。慢rank阶段分解来自真实CANN任务，不表示每核利用率。

**未按范式验收**：在线revision无查看权限、客户StaticKernel API解释及低BS P99整数离散仍待确认。本轮仅为授权代表用例范围；全78点是可选扩展。失败、未完成及无收益也保留原始输出。
