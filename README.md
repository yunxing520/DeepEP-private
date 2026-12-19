# 旧代码线实验记录归档（2026-12-17 至 2026-12-18）

本分支只保存结论和候选代码，不含原始测量数据。

## 来源

- 旧仓库 `yunxing520/DeepEP`（`lueelu/DeepEP` 的 fork）的分支 `perf/megamoe-active-flag-reset-20261218`，取到提交 `22089069e90b943c3ad3bd401aa0662fc6619624`。
- 该分支包含 `perf/megamoe-fragment-overlap-20261217`（`8dfcd57c9d84d44a82c0a8bde98f4893f72d6f4e`）的全部历史。
- 两个分支都基于 `main` 的 `ee501d13ace6421091a7d7ffc649f58a5429a10d`。

## 内容

- `perf-records/<轮次>/` 下的全部 Markdown 说明、候选代码补丁（`.patch`）和 `outcome.json`，路径与原分支一致。
- 共 105 个记录目录。

## 不包含的内容和原因

- 不包含 profiler 归档、打点 JSON 和逐卡、逐 replay 的 CSV，原始数据在分支最新版本中共约 12 GB。
- 这些目录的 README 均写明“未按范式验收”，属于旧口径数据，不能用于性能验收。
- 实验在旧的分片重叠代码线上进行，该代码线已于 2026-12-18 停止演进；候选代码不在 `perf/megamoe-gpt63` 分支中。

## 缺口

- 旧仓库中该分支在 `2208906` 之后还有 16 个提交（R24 到 R27 的证据补录），本归档没有包含。
- 本归档生成于 2026-12-19。
