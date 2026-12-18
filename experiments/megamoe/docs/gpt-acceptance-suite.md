# GPT 一次占卡验收测试

固定入口：`scripts/bench_gpt_acceptance.py`；固定启动脚本：`scripts/run_gpt_acceptance.sh`。脚本保存在仓库中，后续直接使用，不按轮次重新生成。

在 `my_megamoe_node0` 容器、仓库根目录运行：

```bash
bash experiments/megamoe/scripts/run_gpt_acceptance.sh \
  /data03/rrh/code/improve/DeepEP-gpt/performance/gpt-suite-$(date -u +%Y%m%dT%H%M%SZ)
```

默认仅性能：case3/case4 × BS1/448 × balanced/P90，共8个用例。显式追加 `--diagnostics case3` 才运行独立打点：case3 × BS1/448 × balanced/P90，共4个场景。一个torchrun启动16个rank进程，进程内先完成性能，再运行可选打点，仅初始化一次HCCL/Gloo；启动脚本仅获取一次共享设备锁并在整轮结束后释放。

本次同时交付性能和打点，固定命令为：

```bash
bash experiments/megamoe/scripts/run_gpt_acceptance.sh \
  /data03/rrh/code/improve/DeepEP-gpt/performance/gpt-suite-$(date -u +%Y%m%dT%H%M%SZ) \
  --diagnostics case3
```

确认范围无需占卡：

```bash
python3 experiments/megamoe/scripts/bench_gpt_acceptance.py --output /tmp/new-gpt-suite --dry-run
```

可用 `--diagnostics case3` 开启打点、`--cases case3` 缩小模型、`--bs 1` 缩小BS；默认性能范围为用户当前8用例。输出目录必须未存在，防止覆盖历史数据。性能和打点位于不同目录，打点开销不会混入性能汇总。

每臂一张图，8个完整调用；replay默认一次，每个replay舍弃call0/1/2。性能四臂都是同一冻结GPT内核，每个用例保留20个rank-max样本。逐调用准备严格为同stream L2无关数据容量刷新→只回装激活→64KiB NOP→A5同步→算子；SK关闭、完整shape静态编译。每个replay保存64轮A5校准、8个独立deadline及16 rank原始释放/完成记录。

环境变量 `MEGAMOE_SDK`、`MEGAMOE_REFERENCE`、`MEGAMOE_WORK`、`CANN_ENV` 可覆盖已验证的默认依赖路径。缓存通过 `DEEPEP_MEGAMOE_INT4_CACHE`、`DEEPEP_MEGAMOE_TIMING_CACHE`、`DEEPEP_MEGAMOE_ACCEPTANCE_CACHE` 指定，可直接复用已编译缓存。`MEGAMOE_TIMEOUT` 默认5400秒；`PHASE1_DEADLINE_EPOCH` 可设置统一停卡时间；`PHASE1_IDLE_WAIT` 默认900秒。全16卡必须连续健康且空闲60秒才启动，任何占用都会重新计时，避免外部批量测试切换时的短暂空档；`MEGAMOE_IDLE_STABLE_SECONDS` 可显式调整确认时长。此确认仍在同一次设备锁内，等待截止时间不变。

`suite-status.json` 保存完整计划、16个rank PID和已完成组，失败时保存已完成数据及traceback。`performance/<model>/rank_XX` 与 `scalar/case3/rank_XX` 保存inputs、accuracy、raw、CANN profiler和summary；scalar还保存每call的gzip事件。`logs/suite-<session>` 保存设备空闲、拓扑适配和完整运行输出。

本地固定收集与复算命令（不会占卡或重新运行场景）：

```bash
python3 experiments/megamoe/scripts/collect_gpt_acceptance.py \
  --remote-output /data03/rrh/code/improve/DeepEP-gpt/performance/your-suite \
  --archive /tmp/your-suite-evidence.tar.gz
python3 experiments/megamoe/scripts/audit_gpt_acceptance.py \
  --archive /tmp/your-suite-evidence.tar.gz \
  --record experiments/megamoe/perf-records/your-suite
```

复算输出8行 `performance.csv`、4096行 `rank-call-samples.csv` 和原始准备/A5/二进制身份审计。可指定 `--frozen-manifest` 进一步核对冻结库的SHA及完整manifest。每个性能用例按16rank最大Route→Combine耗时取样，四个相同内核臂合并20个保留call样本。

启用打点后，收集一次同一输出目录，再用固定导出脚本生成4张图、全部标量事件CSV和Perfetto trace。绘图依赖matplotlib，导出不会占卡：

```bash
python3 experiments/megamoe/scripts/export_gpt_scalar.py \
  --record experiments/megamoe/perf-records/your-suite \
  --output /absolute/download-folder/scalar
python3 experiments/megamoe/scripts/publish_gpt_acceptance.py \
  --record experiments/megamoe/perf-records/your-suite \
  --output /absolute/download-folder
```

打点独立验核512个rank/call、缓存准备顺序、A5释放、精度及原始二进制身份；按每个replay内call0/1/2舍弃。每图选保留call中接近P50的一次call，再展示该call最长rank的84个AIC/AIV lane，所选call全部16rank写入Chrome trace。全部原始点保留在CSV；标量时钟只在rank内解释。

标准使用上传快照442626b6；在线revision、客户StaticKernel含义、低BS整数P90偏差及物理跨rank时钟解释仍需逐项记录。P90构造目标峰均比1.475、rank内最热slot占比31.8%、全局前20%slot承接79.4%。原始证据完整不代表这些待确认项已完成正式验收。
