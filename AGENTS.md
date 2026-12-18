# 本工作副本的操作约定

- 工作环境：ubx1，Docker 容器 `my_megamoe_node0`。
- 后续源码变更仅在 `/data03/rrh/code/DeepEP-gpt` 中进行；原始 `/data03/rrh/code/DeepEP` 保持不变。
- 中间产物统一放在 `/data03/rrh/code/improve/DeepEP-gpt/`，按功能分类：
  - `build/`：构建目录、编译对象、wheel 和动态库。
  - `accuracy/`：数值参考、精度用例和误差报告。
  - `performance/`：正式计时样本、配对结果和统计。
  - `profiling/`：trace、msprof、CostModel 和反汇编诊断。
  - `analysis/`：设计、分析报告和候选决策。
  - `logs/`：运行日志和环境记录。
  - `cache/`：JIT、工具和数据缓存。
  - `tmp/`：一次性脚本和临时文件。
- 各轮产物在对应功能目录内再按任务或轮次划分，保留其实现身份，避免覆盖旧结果。
- 需要构建、运行或测试时显式指定上述产物目录；不把生成文件混入源码树。

## 每轮优化的验收与 Git 记录

- 后续每次优化尝试均按用户上传的《DC/Mega性能验收范式》验证性能。快照为 `experiments/megamoe/docs/acceptance-standard-snapshot.md`，SHA-256：`04c7ed9866729a315335dd726a0076fe619cf3fc5325dd88111e63817aa8ef67`。
- 每个被测 replay 在同一 stream 的 ACLGraph 中依次执行 L2刷新、仅回装激活 inputs、64 KiB NOP刷新ICache、A5时钟同步、被测算子；SuperKernel关闭、StaticKernel开启。均衡/不均衡负载均覆盖，replay舍弃前三次。
- 不均衡参考线上P99：峰均比1.7、rank内最热slot占比51.4%、全局top20% slot承接87.5%；保存构造方式和实际指标。快速点TokenPerRank为1、448，扫描与验收细项见 `experiments/megamoe/docs/acceptance-standard.md`。
- 候选代码、优化点说明、完整原始性能输出与逐rank/replay数据、可复算汇总、精度及逐项验收结论，一起提交到本仓库Git。正式记录目录为 `experiments/megamoe/perf-records/<日期>_<轮次>/`，细则见其中README。
- 失败、回退、无收益和未完成的尝试同样记录；不能按范式完成测量时保存失败证据、标注“未按范式验收”，不使用旧热缓存口径替代。
- 提交说明记录优化内容、验证结果和未完成项。形成进展及时推送，受阻时保留本地提交和完整Git bundle并说明阻塞。
- 正式验收记录是用户要求纳入Git的受控文件；构建、cache和其他临时产物继续放在已有improve分类目录。
- 用户2026-12-18最新范围：性能只测BS1/2/4/8/10/448/512、case3/case4，每个模型/BS覆盖均衡和P99，共28个性能用例；核内打点只测两个模型的BS1/448，共8个诊断场景。该范围覆盖此前BS1～10/448/480/512及全78点扫描。新范式准备流程、A5、SK/StaticKernel、舍弃前三replay及逐rank原始证据要求不变；性能版与打点版分别报告。
- 用户后续范围覆盖以上范围：性能仅case3/case4、BS1/448、均衡/P90，共8个用例；打点仅case3、BS1/448、均衡/P90，共4场景。新版上传快照SHA-256为442626b603fd56bd83a0ed8a0adc5993b689dbb61062044895be11c6f22906ad；每个replay内舍弃前三call，不能舍弃整个replay。P90目标1.475/31.8%/79.4%，记录整数偏差。
- 用户要求固定测试脚本复用：`experiments/megamoe/scripts/bench_gpt_acceptance.py`一次torchrun在持续的16rank进程中测试全部8/4场景，`run_gpt_acceptance.sh`整轮仅获取一次共享设备锁。脚本及依赖保存到仓库，后续直接使用；不为每个模型/BS重新启动Python或生成新测试脚本。
- 用户进一步要求：每次运行必须测性能，打点可选。固定入口默认 `--diagnostics none`，先完成8个性能用例；仅显式 `--diagnostics case3` 时才在同一次占卡中追加4个case3打点场景。
- 用户本次要求同时交付性能与打点并打包下载；本轮显式 `--diagnostics case3`，范围为8性能＋4打点，默认打点可选行为保持。
