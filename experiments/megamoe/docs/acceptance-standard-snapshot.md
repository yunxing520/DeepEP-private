# DC/Mega性能验收范式

# 速览

为保证多方验证算子性能满足客户要求，严格规范了一套测试范式：

1. 缓存：L2 用无关数据占满、再只把 inputs 装回 L2；ICache 用 64 KiB NOP 清空

2. 顺序：L2 刷新 → ICache 刷新 → 同步拉齐 → 被测算子

3. 负载：均衡 / 不均衡两类都要构造，口径统一、可复现；不均衡优先用线上真实路由。

4. AclGraph：同一 stream 上的普通 device task，可随 ACL graph capture；

# 推荐基线配置：

|**配置**|**取值**|**为什么**|
|---|---|---|
|图模式|使用 aclGraph 测试|消除 host launch 抖动，贴近整网|
|L2 Cache|清理，并把 inputs 装回 L2|复现"冷 L2、只有激活驻留"|
|ICache|64 KiB NOP 清理|复现整网中的 ICache miss|
|同步|通信前加同步拉齐（A3 极小 AllReduce；A5 时钟同步算子）|排除快慢卡|
|SuperKernel|不开|保留 ICache miss 等整网代价，不把 SK 融合收益算进来|
|StaticKernel|开|贴近整网静态 kernel 形态|
|负载|均衡 / 不均衡均需构造|均衡给理想下限，不均衡贴近线上|

**看板刷新测试步长****：**TokenPerRank 1\~512\(1～16 需要密集测试，按8间隔测试）

**快速测试****：**低时延选用TokenPerRank = 1，高吞吐选TokenPerRank = 448

**是否需要舍弃？\-\> Replay时 舍弃每个reply中重复的前三个call即可**

# 参数与影响说明

从单算子性能测试，不同测试条件的设置会对最终的结果产生影响\-\-比如我们可能看到的单算子的性能比整网性能好，抑或比整网性能差，这里以moe为例，介绍下不同的测试开关对结果的影响。

|特性|影响范围|描述与说明|对耗时影响|
|---|---|---|---|
|精度设置|通信/计算/通算|无需多言，精度和量化方式必须完全对齐|\-|
|负载均衡|通信/计算/通算|必须统一构造负载均衡/不均衡的方式：<br>- 负载均衡：同样是负载均衡，不同的构造负载均衡的方式之间性能存在较大差异（比如完全随机，或者基于特定规律均衡）<br>- 负载不均衡：moe的负载不均衡在开源模型/内场模型基本都遵循二八定律\-\-20%的专家处理80%的token，可以通过采集一个线上服务时间切片的routing info真实负载，来直接模拟线上不均衡情况，也可以通过特定脚本构造|\-|
|图模式（aclGraph）|通信/计算/通算|非特殊情况，所有算子都建议入图测试|\-|
|SuperKernel|通信/计算/通算|单个算子SK融合n个后测试，最终单算子的性能为总性能/n，用来模拟算子开启SK后的性能|3～5us<br>|
|StaticKernel|通信/计算/通算|是否开启StaticKernel|2～3us|
|ICache|通信/计算/通算|如果不清理ICache（如单个算子循环100次），会导致算子性能显著好于整网：整网中单个算子都存在一定的ICacheMiss导致的性能下降（可以通过SuperKernel优化）|3～5us|
|L2Cache|计算/通信/通算|L2Cache对性能的影响是比较复杂的，先看什么东西会放到L2Cache上：<br>1. 上一个op的输出，也是当前op的输入<br>2. GEMM类算子的Weight（可能会ByPass L2）<br>3. Attention类算子的KV（可能会ByPass L2）<br>对于性能的影响，我们将计算类和通信类算子分开来讲<br>- 计算类算子：必须清理L2Cache（不能贷款CMO的收益）<br>- 通信/通算类算子：建议清理L2Cache，一个通信算子多次循环执行，也会导致看到的性能结果比整网中要好<br>综合来看，最能仿真单算子在整网中的性能方案是先清理L2Cache，然后再把待测试算子的输入放到L2Cache上，这种方式最接近整网的结果，但是实际执行中简单起见，可以采用清理/不清理L2的策略。<br>> 清理L2Cache建议采用max算子，防止sum/zero类算子在清理了L2Cache的同时导致下一个算子的每次读写都触发victim。<br>> <br>> |较大|
|同步|通信/通算|评估纯单算子通信性能必须排除快慢卡，需要加同步操作。|较大|

# 构造方法：

## 构造顺序

\[① L2 刷新\] → \[② 64 KiB NOP ICache 刷新\] → \[③ 极小 AllReduce 拉齐 rank\] → \[④ 被测算子 dispatch\]

```Python
# 循环外预分配，避免循环内显存分配抖动
sync_buf = torch.zeros((1,), dtype=torch.int32, device=device)   # 4 Bytes，全 0

# 时钟同步算子需要此操作
if A5:
    # ── 循环外：一次性 ──
    align = ClockAlign(group, lead_us=200_000)
    align.calibrate()          # ping-pong 64 轮 → 各 rank offset；all_gather 校验全 

def _run_one_iter():
    # (1) 清理 L2 Cache
    flush_l2_cache()
    # (2) 把 激活 加载进 L2（保证只有 激活 驻留）
    _load_inputs_to_l2(inputs, device)
    # (3) 64 KiB NOP 清 ICache
    nop_fn()
    # (4) 同步拉齐操作：A3用极小 AllReduce（不影响 L2）/ A5 用时钟同步
    if A3:
        dist.all_reduce(sync_buf, op=dist.ReduceOp.SUM, group=group)
    Elif A5:
        deadline = align.next_deadline()     # host：all_gather 本地 cycle → 同一 reference_cycle → 减 offset
        sleep_until(deadline)                 # device：自旋到点，其后零插入
    # (5) 被测算子
    executor(inputs)
```

**上述所有算子都在同一个Stream内**

## L2Cache构造方案

**容量填充：**分核读 \+ D2D Copy \+ CMO Prefetch，用无关数据占满 L2，把被测算子残留行挤出去

1. 分核读  spot\_l2\_read\_flush\(source\)        只读，覆盖整份 L2

2. D2D Copy aclrtMemcpyAsync\(source→destination\)  读 \+ 写，一整份 L2 流量

3. CMO Prefetch aclrtCmoAsync\(cmo, PREFETCH\)   再预取一整份进 L2



- **三块独立 buffer**：`source` / `destination` / `cmo`，各一份 L2 容量（910C 约 192 MiB × 3）。D2D 必须用独立源/目标地址，否则读写同一块形不成有效容量占用。

- **容量与分片**：`per_core = ceil(L2_bytes / AIC核数)`，按 512 B（L2 cache line）对齐；`buffer_bytes = per_core × AIC核数`，保证最后一个 block 不越界。

- **分核读 kernel 示意**（完整实现见 `kernels/cache_flush/cache_control.asc`）：

化简方案：`torch.max(l2_flush_buf)`



**Input L2 可以用CMO把tensor 取回来**

## iCache构造方案

清理ICache的推荐方式是创建一个64KB的NOP（完全Flush ICache的大小），确保下次操作必然ICacheMiss

> ```Plain Text
> __aicore__ inline void Run64KScalarNops()
> {
>     __asm__ __volatile__(
>         ".rept 16384\n"
>         "nop\n"
>         ".endr\n");
> }
> ```
> 
> 为什么不推荐使用插入一个任意其他算子来清ICache：防止对L2Cache等资源产生影响
> 
> 

## 同步拉齐操作（跨 rank 对齐）

**目的**：把不同 rank 的 dispatch 拉齐到**同一个瞬时启动**。dispatch 是集合通信算子，各 rank 启动时刻不一致有快慢卡问题。

A3 上的实现是**极小数据量 AllReduce，见之前的伪代码**

A5 的时钟同步方案比较特殊：

A5要经过**三步**

1. **校准**：rank0 与其他Rank做对齐，确认每个卡和Rank0之间的时钟差距。

2. **约定**：rank0 发令，告诉每个卡相互之间如何同步

3. **放行**：各卡 `deadline = reference_cycle - offset`，kernel 内自旋到点立刻 launch 算子。

**参考：**

[https://github.com/baimangmang3/DeepGEMM-Ascend-public/blob/release/v0.1.0/docs/megamoe-clock-align.md]()

# 负载不均构造方法：

真实负载场景的流量分布场景片段如下：

峰均比：EP域内 rank 最大收到的路由行数 / 平均每 rank 收到行数

热点占比：该 rank 最热 slot 接收行数 / 该 rank 总接收行数

|指标|Mean|P50|P90|P99|Max|
|---|---|---|---|---|---|
|峰均比|1\.35|1\.3|1\.475|1\.7|2\.3|
|rank 内最热 slot 占比|20\.4%|18\.0%|31\.8%|51\.4%|100%|
|全局 top 20% slots 承接占比|62\.7%|59\.4%|79\.4%<br>|87\.5%<br>|\-|

建议：不均衡度在P99值为最极端，因此负载不均衡场景的参数构造方式建议参照P99的case进行验证。

## 执行线上路由方法

|模式|做法|适合|
|---|---|---|
|**一次捕获 \+ 逐 case 换路由**<br>|捕获一张图，route/mask 是图输入；<br>之后每个 case `copy_` 进同一块 buffer 再 replay|7700 全量性能扫描、做 A/B 版本对比|

可参考如下文档：

[REAL\_ROUTING\_REPLAY\_GUIDE\.md](https://my.feishu.cn/file/BXtTbBV53oNkeRxEGDicwUjYn4c?from=from_copylink)

# 参考实现代码仓

https://gitcode\.com/LiuZonggu/moe\-comm\-bench



