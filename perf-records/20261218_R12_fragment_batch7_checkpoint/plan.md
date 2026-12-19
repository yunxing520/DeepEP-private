# R12 七 fragment 批次实施计划

> 执行方式：当前会话逐项执行。用户限定 GPT、禁止子代理，覆盖技能中的代理交接建议。

**目标：** 验证七 fragment 是否减少 GMM1/GMM2 在 28 AIC 上的批次尾部空闲。

**架构：** 从隔离的 r11-source 复制 r12-source，串行 baseline 不变。只生成 liquid_fragment.hpp 的 batchSize=7；继续使用现有两批次 GMM1/GMM2 顺序、28 个 projector、K256 双 bank 反量化和三 slot L1 协议。dispatch_overlap=false、Combine baseline/prefetch2；权重反量化仍位于被测调用内部。

**技术栈：** Python 源码生成、C++17、bisheng dav-3510、SHMEM URMA、ACLGraph、EP16 A5。

## 任务 1：独立调度测试

- [x] 新建 r12-source/experiments/megamoe/tests/w4a8/test_fragment_batch.py。
- [x] 提取真实 Cursor、MatmulBatch、LiquidFragment 循环，在主机 C++ shim 下执行；分别遍历两 shape、28 核、两 AIV producer、空 expert、单 expert、1→448→1 路由变化及尾批。以独立逐 expert/row/column oracle 比较每个 task、group 和 sequence，不用模型输出代替实际 C++。
- [x] 验证全容量 flag 地址互斥、消费者都有唯一 writer、replay 清零不越界。
- [x] 运行 `test-venv/bin/python -m pytest r12-source/experiments/megamoe/tests/w4a8/test_fragment_batch.py -q`，保存 RED 原始日志。

## 任务 2：候选和参数传递

- [x] 新建 int4_fragment_batch_source.py：`fragment_batch_variant(text,batch)` 只允许整数4/7，4原样返回，7准确替换唯一 `constexpr uint32_t batchSize = 4;`；锚点改变报错。
- [x] int4_native._compile 增加 fragment_batch=4，7只允许 plain fused URMA fragment、无 dispatch/trace/fragment_trace；生成头文件和编译 flag `-DDEEPEP_LIQUID_FRAGMENT_BATCH=7` 纳入 cache identity。
- [x] LiquidKernels 从 DEEPEP_MEGAMOE_FRAGMENT_BATCH 获取选项，with_static_shape 保留；静态 manifest 保存所选 generated header SHA。
- [x] bench_fragment_acceptance.py 增加 --fragment-batch 4/7，实际 candidate.lib 编译与 candidate.fragment_batch、environment/report 均记录，同场 baseline=4；非 fragment candidate 拒绝7。
- [x] 运行实际生成 C++、native full shape identity、环境传递及相关回归，保存 GREEN 输出。11项候选测试/30项相关回归通过。

## 任务 3：设备编译和备份

- [x] 上传到 analysis/goal-20261217/r12-source，独立 cache fragment-batch7；编译动态及两 case 的 BS1/448 共5库，保留完整 stdout/stderr 和 generated SHA。
- [ ] 在 checkpoint 中保存候选源码、patch、RED/GREEN/编译日志、做法及未完成项；代码和记录同一次 Git 提交，推送、bundle、远端 clean 同步。

## 任务 4：Golden 和冷缓存快测

- [ ] 仅在已完成扫描批次之间，复用 phase1 队列和 EP16 device lock；不得读取未结束扫描作为结果。
- [ ] Golden 两case BS1→448→1；每rank独立参考零错误及stats必须通过。
- [ ] 每轮前读取在线标准，在线失败保留原文；核对快照 SHA04c7ed9866729a315335dd726a0076fe619cf3fc5325dd88111e63817aa8ef67。
- [ ] 两case×balanced/P99×BS1/448×ABBA/BAAB，每arm8replay舍弃前三，保存完整 profiler、真实 Route→finalCombine span、准备任务和 A5 raw 逐rank/replay。
- [ ] 对照 R11/四fragment/serial；失败、回退、无收益也同次归档提交。在线revision、客户StaticKernel接口和低BS P99整数偏差未解决前整体标为“未按范式验收”。

## 假设与停止条件

case4七fragment GMM1有84列task、GMM2有112列task，分别等于28×3/4；case3任务70/105，尾部比例可能减少。七批次也可能增大 SwiGLU等待及启动尾部，不能从整除推导性能收益。截止北京时间2026-12-18 11:00，保留未完成项；生产0dd000fb不替换。
