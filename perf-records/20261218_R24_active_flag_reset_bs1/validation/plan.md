# R24 Active Flag Reset Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 缩短DeepEP-gpt fragment流水启动时AIC/AIV0等待AIV1清零同步标志的时间，保留R23数学、流水、SHMEM与新范式准备。

**Architecture:** 仅在独立候选中把当前fragment可读的同步flag清零范围限制到 `min(allocated_capacity, current_total_rows)`。每个fragment至少含一行，故当前fragment数不超过total_rows；TileFlag和ActFlag的地址布局及capacity参数保持原样。total_rows大于capacity时直接执行原连续清零循环，只有小负载使用两个分离的区间，仍保留唯一的SyncAll和原来所有依赖。

**Tech Stack:** Python源码生成、C++ CPU语义测试、AscendC/CANN 9.2.T101、EP16 ACLGraph、原始profiler和逐rank/replay审计。

执行方式：用户已要求继续优化，在当前会话内按测试驱动步骤直接执行；不创建子代理。模型范围只DeepEP-gpt；原production python/csrc、DeepEP-glm及其他任务新建的decode/transfer文件保持不改。

---

## 文件与基线

- Git源：`/tmp/megamoe-goal-1217/source`，基线 `8dfcd57c9d84d44a82c0a8bde98f4893f72d6f4e`。
- 新本地分支：`perf/megamoe-active-flag-reset-20261218`，避免复用其他任务可能继续提交的原分支。
- 隔离源码从 `/tmp/megamoe-goal-1217/r23-source` 复制至 `/tmp/megamoe-r24-20261218/runtime-source`，排除pycache；不是把214k条历史record复制成运行源码。
- Modify: `runtime-source/experiments/megamoe/python/deep_ep_experimental/megamoe/int4_native.py`。
- Create: `runtime-source/experiments/megamoe/python/deep_ep_experimental/megamoe/int4_fragment_reset_source.py`。
- Modify: `runtime-source/experiments/megamoe/scripts/bench_fragment_acceptance.py`。
- Create: `runtime-source/experiments/megamoe/tests/w4a8/test_fragment_active_reset.py`。
- 正式记录：Git源的 `experiments/megamoe/perf-records/20261218_R24_active_flag_reset_<phase>/`；每次保存候选代码、测试输出、生成header/binary SHA、性能原始输出及说明。

## Task 1: 测试先行，证明flag覆盖和布局

- [ ] 建立测试，先用R23真实旧清零循环构成CPU可执行函数，测试未启用的新variant应精确保留源文本，启用后应保留未被当前调用使用的尾部flag。
- [ ] CPU stub只替代Ascend读写和block id；C++执行被测生成的清零函数。Python从非负、稳定、单调ends独立生成所有256行fragment，检查每个fragment两阶段TileFlags、所有需要的ActFlags均为0；检查ActFlag仍从`capacity*32`起，InputFlag段未改。
- [ ] 用cap=641/864、total=0/1/8/14/128/448/3584、40%热点不同位置、随机prefix及64位total验证。每个case调用全部28个worker；zero experts不读取ends。1→448→1与热点切换复用同一flags数组，旧标志不能在当前实际fragment中残留。
- [ ] 保存RED完整日志。失败应来自旧代码把无用尾部flag也清零或缺少variant能力，不能是编译/导入错误。

预期启用后的设备函数：

```cpp
__aicore__ inline void ResetActiveFlags(__gm__ uint32_t* flags, uint32_t capacity,
    __gm__ int64_t* ends, uint32_t experts)
{
    const uint64_t rows = experts == 0 ? 0 :
        static_cast<uint64_t>(AscendC::ReadGmBypassDCache(ends + experts - 1));
    const uint32_t used = rows < capacity ? static_cast<uint32_t>(rows) : capacity;
    if (used == capacity) {
        const uint32_t lines = capacity * (32 + cores);
        for (uint32_t line = get_block_idx(); line < lines; line += cores)
            AscendC::WriteGmBypassDCache(flags + line * flagStride, uint32_t{0});
        return;
    }
    for (uint32_t line = get_block_idx(); line < used * 32; line += cores)
        AscendC::WriteGmBypassDCache(flags + line * flagStride, uint32_t{0});
    for (uint32_t line = get_block_idx(); line < used * cores; line += cores)
        AscendC::WriteGmBypassDCache(flags + (capacity * 32 + line) * flagStride, uint32_t{0});
}
```

不能把ActFlag基址改成used*32，不能只清一个连续used*60区间，不能用上一轮缓存的rows。当前合法ends由内部route/map生成；无符号转换遇到非法负数退为完整清零，不扩展非法输入合同。

## Task 2: 最小源码生成与编译选择

- [ ] 实现 `active_reset_variant(source, enabled)`，严格bool；关闭逐字返回原source；开启必须唯一匹配原projector清零循环，加入上面helper并只替换该循环为 `ResetActiveFlags(flags, capacity, ends, experts);`。
- [ ] `_compile(..., fragment_active_reset=False)`：启用只允许urma+fused+fragment_overlap、非dispatch_overlap的路径；增加flag `-DDEEPEP_LIQUID_FRAGMENT_ACTIVE_RESET=1` 与生成模块hash。hook在phase/ready/route/shortcut变体之后执行。关闭时不改变inputs、flags和generated header。
- [ ] LiquidKernels读取 `DEEPEP_MEGAMOE_FRAGMENT_ACTIVE_RESET` 0/1，传入动态compile与with_static_shape；非法字符串拒绝。原默认0。
- [ ] benchmark增加 `--fragment-active-reset`，只在B编译和report字段启用，A保持冻结R23；不能按load标签选择代码。
- [ ] 运行新测试与相邻fragment CPU测试并保存GREEN；核对Matmul/Projector/SyncAll/flags地址及SHMEM原代码未变。

## Task 3: 隔离编译、Frozen baseline、Golden

- [ ] CANN source和driver库环境下确认所有16个NPU空闲；编译缓存用新的r24目录，不动其他任务缓存。
- [ ] 独立容器运行目录 `/data03/rrh/code/improve/DeepEP-gpt/analysis/r24-20261218/runtime-source`。
- [ ] 编译case4 BS1/448的R23控制和R24候选；关闭新flag时binary/header与R23对应库SHA一致。先存生成文件和全部身份，再NPU。
- [ ] 动态候选运行case3/case4的1→448→1 CPU Golden + eager/ACLGraph，保存逐rank结果。性能环节每arm仍独立检查正确性。
- [ ] 原源代码与当前实验、CPU日志、编译原始输出及说明同次提交。Github推送失败保留本地提交/bundle并明确原因。

## Task 4: 少量代表用例，完整冷准备

- [ ] 从已验证`goal-run-ep16-current.sh`派生独立r24 runner，使用独立source/cache/output与SHMEM endpoint。去掉上一轮11:00截止环境；每个独立BS command的timeout仍为1800s，保存真实returncode。
- [ ] 分开执行case4/BS1和case4/BS448，每个均衡+P99、ABBA四arm、8 replay。共4个point/load，Golden96、profiler256、rank/replay2048、prep2048、retained A5 groups80。
- [ ] 同stream保留L2 flush/仅input回装/64KiB NOP/A5/算子；SK关闭、完整固定shape、丢前三。不缩短1.5s clock lead，不放宽raw A5保护，不用旧口径代替。
- [ ] 每个command完成后立即收集/审计/备份；如果一个失败，已完成BS独立保留，不把整轮当完整。
- [ ] 重算每replay 16rank最大Route→Combine跨度，同arm两次共10样本P50；选actual critical rank分解fragment启动/compute变化；只报告同场对照。
- [ ] 记录在线标准读取与快照SHA；在线revision、客户StaticKernel特定API、低BS整数P99偏差仍待验收。全78点为用户允许的可选扩展。

## Task 5: 保护并归档

- [ ] 本地备份新分支和每阶段incremental bundle。
- [ ] 远端原repo目前另有6个untracked decode/transfer文件，不能用旧sync脚本要求remote clean来覆盖或删除它们。新建独立Git镜像/运行目录，从remote原repo只读取base对象，再导入增量bundle；原repo工作树不推进。
- [ ] GitHub使用已有授权能力正常尝试推送新分支；旧credential broker已到期，不输出或落盘token。缺少有效凭据时保留本地与远端isolated Git bundle，注明推送阻塞。
- [ ] 用户workspace最终结果使用独立 `docs/DeepEP-gpt-R24-20261218/`，保存做法、真实数据、验收缺项和恢复说明；先前性能归档和rt312图不改写。

## Review

安全依据只用fragment count≤total rows；此处缩小清零的是读写范围，不改allocation和任何flag地址。小BS可能减少启动清零压力，大BS走原完整清零，但实际收益必须通过NPU同场测量。若没有收益或失败，同样归档；不以CPU/Golden通过声称性能验收。
