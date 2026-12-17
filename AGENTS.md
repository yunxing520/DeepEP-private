# 工作约定

- 后续性能优化产生可复核的进展后，及时提交到 Git 备份。提交说明记录优化内容、验证结果和未完成项；远程可用时及时推送，推送受阻时保留本地提交并说明阻塞。
- 后续性能优化的验证与验收，以用户指定的飞书文档为准：https://zcn7nmbbmmwh.feishu.cn/wiki/HSISwiikMij91JkVa6TcTF5KnEb?from=from_parent_docx 。每轮验收前读取并记录文档版本，逐项记录标准要求、实际结果、证据和结论。正文不可读取或验收项未完成时，明确标为待验收；CPU 回归和局部测试通过不等同于符合该标准。
- 用户已补充上传《DC/Mega性能验收范式》，当前以此可读取快照执行验收，SHA-256 为 `04c7ed9866729a315335dd726a0076fe619cf3fc5325dd88111e63817aa8ef67`。严格执行同一 stream 的 ACLGraph：L2 刷新、仅回装激活 inputs、64 KiB NOP 刷新 ICache、A5 时钟同步、被测算子；SuperKernel 关闭、StaticKernel 开启，均衡与不均衡都覆盖，replay 舍弃前三次。在线版本尚未取得，不声称与快照版本一致；此前热缓存结果需按此范式复验。
- 每次 `DeepEP-gpt` 优化尝试都按上述新范式验证，将候选代码、优化点说明、原始性能输出、逐 rank/replay 样本、汇总与验收结论一起提交 Git。正式记录放在 `experiments/megamoe/perf-records/<日期>_<轮次>/`，失败、回退、无收益和未完成尝试同样保留。未能按范式测量时保存失败证据并标注“未按范式验收”，不以旧口径代替；提交说明记录未完成项，推送受阻保留本地提交和 bundle。详情见 `experiments/megamoe/perf-records/README.md`。
