<!-- gpt-goal-overlap-1217 -->
### GPT 跨阶段并行专项（持续到 2026-12-18 11:00）

R3 已将 SHMEM dispatch/gather 接入 fragment MIX。AIV0不等输入先展开K256，AIC等待当前fragment输入，AIV1推进发送/gather/SwiGLU/返回；独立trace观察到16rank的dispatch WQE提交与实际展开有交集，但不代表网络利用率。四shape和两case Golden通过；BS448均衡case3回退31.93%/33.26%、case4回退29.27%/29.34%，P99回退case3 21.32%/22.30%、case4 18.01%/18.75%，失败证据已推送46594d2。

R4改为8-row连续gather，同源且同128-row packet才合并DMA，gather先于Projector队列预留UB/事件。四shape、Golden1/448/1、ABBA/BAAB两case两load两BS通过；1024profile归档、8192rank/replay算子/准备流程、320保留A5组完整记录，max skew0.001µs。BS448均衡case3回退25.39%/25.99%、case4回退30.52%/30.57%，P99回退case3 24.52%/24.23%、case4 24.84%/24.40%，BS1亦全回退。真实Route到finalCombine的16rank最大span、丢前三后P50；正数为回退。完整失败记录已提交推送3b486658，远端已核对干净同步。

R5候选已实现双AIV各K128，Cube恢复双PeerFlag。AIV1权重cursor独立于投影cursor，每次一个quantum，先非阻塞检查当前fragment的全部InputFlag/ActFlag，再提交半tile返回通信循环；首版没有GM credit，L1硬件empty等待仍存在，只依赖已生产且已检查就绪的本核较早任务，实际等待气泡尚待trace。producer99328B+Projector106560B+gather32800B共238688B，使用真实TBuf地址，双方独立drain。首版FetchEventID不保留事件占用位，双bank和Projector队列复用ID；首次case4 BS1全16rank报507014，失败记录已推送2b50e70c。

R5B改用AllocEventID保留四类双bank和gather事件，在drain之后Release；依赖模板调用关键字的编译失败也完整记录。新增红绿测试及全部30项CPU回归通过；实际C++游标两个shape18组路由50,787任务此前通过。四shape主bisheng编译、两case BS1→448→1 Golden/ACLGraph均通过，96逐rank样本零误差，首次超时消除。修正检查点197cf5ae及完整冷缓存验证447081ee均已推送。8192真span/准备流程、320保留A5组和1024profile全部归档，max skew0.001µs。16点全退化：BS448均衡case3 +76.74%/+78.84%、case4 +120.41%/+125.33%；P99 case3 +87.25%/+89.28%、case4 +109.22%/+109.82%。正数为变慢，默认关闭。下一轮R5C优先减少AIV1每K-group返顶层的poll次数，尝试quantum4/16，仍保留新fragment/phase就绪和L1 empty；独立half trace随后补齐，均尚无收益结论。

R5C检查点0dd000fb已推送：HALF_QUANTUM=1/4/16默认1，批量推进仍逐fragment/phase核对全部就绪且保留L1硬件empty。33CPU通过，实际C++54routing/quantum组合138510任务与oracle一致、pending不推进；quantum4/16各四shape隔离编译通过。两quantum主工作树Golden均两case BS1→448→1/ACLGraph通过，共192逐rank样本零误差、原始console gzip保留。quantum16完整冷缓存验证390694cc已推送：8192准备/真span、320 A5组、1024 profile无不完整；16点全退化。BS448均衡case3 +47.56%/+49.51%、case4 +61.93%/+62.93%，P99 case3 +50.19%/+52.05%、case4 +57.18%/+57.34%。正数为变慢，不能作为改善版本。quantum4完整冷缓存5b0de3cd也已推送：16点全退化；8192准备/真span、320 A5组、1024 profiler和96零误差Golden rank样本完整。BS448均衡case3 +46.78%/+46.01%、case4 +65.49%/+65.46%；P99 case3 +49.26%/+48.51%、case4 +57.22%/+57.72%。q4/q16均不能作为改善版本。

双AIV half trace已在独立副本实现：AIV0用保留原gmm::Produce依赖的诊断helper，AIV1保留WeightCursor、原UB事件、quantum就绪和drain；计时终点在原V_MTE3完成之后、L1 empty等待之前。decoder只在half模式允许AIV1展开事件；36项相关CPU通过，quantum1/16包含两case的动态诊断bisheng编译通过。首次NPU启动因runtime包漏带liquid_ep16 reference模块失败，203b5d07已保存原始日志与修复；补带原reference后两case、BS1/448、两load均PASS，逐rank/replay trace完整性和阶段交集正在审计；不能把标量区间交集当成网络/引擎利用率，也不能替代验收性能。独立脚本沿用设备锁、原SHMEM拓扑和11:00截止。

R7以Cube累计消费进度约束第二producer最多提前三L1槽；不足credit立即返回sender/gather/activation调度，仍保留硬件empty与禁用分支原就绪检查，默认关闭。独立35CPU和实际C++108组合277020任务通过，检查延迟消费、三槽上限和oracle序列；四shape隔离编译通过，当前正在隔离执行NPU Golden1→448→1，之后测严格冷缓存ABBA/BAAB；尚无本候选性能收益结论。候选与原始证据已单独推送d95c8ca1；half trace检查点48547546、R6 metadata检查点1bd80392也已推送。动态trace未保留原临时源码，已明确标为同生成器重建，并单独保存实际二进制hash。

R6 metadata已按差异集成到当前0dd000fb隔离副本，保留HALF_QUANTUM。c95ed7d9已推送候选完整文件/diff、30 pytest+5 metadata检查及四固定shape编译证据。正常主实现仍未应用；NPU Golden/性能等待R7之后，metadata方案单独测量，不混入双producer或trace。三项新检查点分别提交后一起推送，增量bundle已生成；容器主Git已同步至c95ed7d9且干净，本地主源码未改，正在写入新trace记录。

小metadata SHMEM peer-pointer MTE方案作为独立R6预研，ryan参考faca048f：保持原握手，counts与packet base经MTE3完成后再发布序号，不混入R5。模型覆盖单写者、32B对齐、空边和BS收缩/增长；隔离实现的5项测试及四shape编译通过，尚未NPU Golden/性能。78点看板已拆10批，每批≤8点，尚未执行。

MARLIN/QQQ/QServe、cannbot和CostModel用于设计，950DT模型不冒充950PR校准预测。当前“未按范式验收”：快照SHA256 04c7ed9866729a315335dd726a0076fe619cf3fc5325dd88111e63817aa8ef67重新读取；03:13在线再次3380004无权限，revision未知。CANN9.2官方定义为编译时shape已知、运行时不传shape，现有四套ASC符合静态结构条件，原始来源与分析已入447081ee。op_compiler消费API dump打包，该流程尚未为直接launch的自定义ASC执行，不改benchmark环境；客户对特定包流程的要求、BS1 P99离散和78点扫描仍待完成。
<!-- /gpt-goal-overlap-1217 -->
