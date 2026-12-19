# R16 分组内部时间线诊断计划

> 当前会话直接执行，不创建子代理，不暂停等待确认。用户授权持续优化至北京时间2026-12-18 11:00。R15候选冻结，R16在独立目录采集诊断证据，性能对照仍以无插桩R15两pair为准。

**目标：** 证明或证伪19/9独立分组在设备上的跨fragment GMM1/GMM2/SwiGLU观测窗口重叠，并定位组间等待。原trace只接受双Cursor和28核ActFlag等待锚点，不能直接用于R15单Cursor/19核等待，需要独立trace入口。

**架构：** 从已编译并备份的r15-source复制r16-source；不修改r15-source及生产0dd000fb。新增`int4_fragment_phase_trace_source.py`，对已经生成的phase split源码做窄插桩，新增namespace/入口`fragment_phase_trace`/`liquid_fragment_phase_trace`。保留现有Timer（84 lane、2048 event、asc_get_system_cycle、Tag）、事件编号和scalar envelope语义；不增加WaitFlag/SetFlag/intra-arrive/intra-wait/SyncAll。正常split源码与cache identity不变，trace是另一入口/库。

## 1. RED：真实源码与入口

- [x] 新增phase trace测试，先证明缺少生成器、新native参数和trace wrapper/CLI。执行真实生成的MatmulBatch/scheduler：用Timer stub记录AIV0权重提交，核对19/9 phase/fragment/expert/column/lane、所有column、环sequence和两shape。Projector实际Run保留原ownership回归，新增源码中phaseTag/7/5/6事件检查。
- [x] 对比未插桩与插桩的全部硬同步、L1生产/消费、GM flag读取/写入次数及分组调度；精确锚点漂移/重复必须拒绝。false默认路径与R15选库不变。
- [x] native `fragment_phase_trace=False`只接受split=true、dynamic、无legacy trace/dispatch/Combine其他变体；新增入口argtypes为正常fragment参数加trace指针。实际生成头文件/库flags/cache分离测试。
- [x] PhaseTrace.decode/read沿用原role/overflow/interval校验，再核对非kernel事件phase和物理core分组；边界core18/19、invalid phase及zero-work lane覆盖。仍只在同rank、不同fragment之间计算union overlap。

## 2. GREEN：窄插桩与包装

- [x] 复制原`int4_fragment_source.instrument`的明确替换流程为独立phase instrument，适配单`base`的两次Matmul、一次activation/return调用、phase0Cores等待19锚点；新namespace/入口，正常源码保留。AIC事件1/2、AIV0事件3/4、AIV1事件5/6/7、GMM2等待8、FIX完成9、kernel0；原数学/flag及队列保持。
- [x] native加入新生成器源码和生成内容SHA，`-DDEEPEP_LIQUID_FRAGMENT_PHASE_TRACE=1`和独立trace header，注册新func。legacy `fragment_trace`仍拒绝与split混用，原plain trace保持。
- [x] 新PhaseTrace.create代理参照FragmentTrace.create：capture前分配/编译，kernels copy明确split=true/batch4，代理调用真实phase trace入口并追加data指针；保留SHMEM通信函数argtypes。read校验实际分组，trace库和所有选择字段保留。
- [x] benchmark增加`--phase-trace`，只允许`--fragment-phase-split --arms fragment`且无profile/static shape/legacy trace。验证后沿用trace采集流程；trace environment与summary明确实际trace_library、phase split、diagnostic_only。无插桩性能逻辑不改变。
- [ ] RED/GREEN、phase与原trace/native/shape/ownership回归、所有失败保存；SDK编译动态split trace和plain trace control，核对真实入口及SHA，检查点Git/push/bundle/容器clean同步。

## 3. 设备诊断与记录

- [ ] 先完成R14 serial/control两pair、R15 Golden及无插桩serial/control两pair；期间R16 CPU/SDK编译可独立推进。R15 Golden失败则记录失败，诊断按实际条件安排，不越过正确性结论。
- [ ] 新轮先读取在线标准并保留权限3380004/未知revision与快照SHA。用现有same-stream冷准备与ACLGraph执行独立plain trace control和split phase trace：两case×BS1/448×均衡/P99，8 replay、舍弃前三；无独立NPU profiler与trace混测。
- [ ] 每rank/replay原始interval、trace data count/overflow、shape/selected trace库SHA、独立reference/graph结果、same-stream准备记录和Chrome JSON入Git。失败/不完整/overflow也保留，不编造缺少事件。
- [ ] 每rank分别审计phase0 core0～18、phase1 core19～27，同rank不同fragment的GMM1/GMM2/SwiGLU/weight overlap；AIC envelope含数据等待，weight submit不是engine busy time，不能据此宣称利用率或速度。
- [ ] 根据真实最后保留replay生成可查看的pipeline图/Chrome trace，按rank分开、原始cycles保留，不把未对齐rank叠到一个时钟。图、原始数据、生成脚本、说明同次Git备份。

## 边界与未完成项

诊断的scalar store会扰动时间，不能拿trace数字代替R15无插桩冷缓存性能。现有overlaps已经要求same-rank与distinct-fragments，不新增跨rank时钟假设。任何收益结论以R15同场batch4和serial两pair的完整实测为准。在线revision、客户StaticKernel特定包/API、低BS P99整数离散和full78仍待验收；整体未按范式验收。
