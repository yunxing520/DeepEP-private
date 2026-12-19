# R16 独立19/9阶段时间线诊断检查点

从冻结R15源码复制独立r16-source，新增fragment_phase_trace namespace和liquid_fragment_phase_trace入口，正常phase split与plain fragment入口及选库不变。动态trace使用原84lane/2048event Timer与asc_get_system_cycle，记录AIC GMM1/2、AIV0权重提交、AIV1 tile等待/SwiGLU/return、GMM2 ActFlag等待与FIX完成。不新增WaitFlag/SetFlag/intra-arrive/intra-wait/SyncAll或GM flag操作，正常R15两库SHA一致。各事件校验角色、phase与物理core0～18/19～27，只在同rank不同fragment之间计算union overlap，Chrome保留独立rank origin。

14项RED后首轮13通过/1锚点漂移检测失败，收紧完整语句换行后14通过；加入真实插桩Projector执行验证后16通过。原47回归首轮发现phase对照测试直接写os.environ未恢复，导致随后SIMD4 fixture继承fragment开关；修正测试恢复，47通过。最终63测试通过，实际C++源码和stdout保留，包含两shape、空/单expert/尾fragment、1→448→1、列/行归属、生产环、19个ActFlag消费者、返回目的行和reset。CPU math shim不提供数学正确性结论。

split_trace/plain_trace/split_normal/plain_normal四库bisheng和真实nm入口通过，动态生成头SHA及正常控制库与R15 SHA核对。编译后只同步测试环境恢复修正，并重新核对全部395runtime文件；编译时和最终hash分别保留。SDK警告完整保留，不屏蔽原始输出。

在设备诊断前补充每replay lane header记录：解码前写版本/count/overflow/active，失败不会丢失事件数证据。新增2项RED，22项相关GREEN；只改变host reader和benchmark，新test加入后396runtime字节再次核对，编译输入和4库不变。早期63项、后续22项对应65个独立测试契约，不伪称同一次跑65项。

首次回收误用R16 cache key寻找R15库而报FileNotFoundError；JIT key含源码目录include路径，隔离目录会改变文件名。改用实际R15编译日志中的两个路径后核对正常库SHA相同，失败脚本与原始log保留。

**未按范式验收。** 当前只有CPU/SDK证据，未采集设备时间线，不提供性能收益结论。后续同stream冷准备独立split/plain诊断，不混NPU profiler；scalar store会扰动时间，weight submit不是engine busy，AIC envelope包含等待。设备收益以冻结R15无插桩两pair为准。诊断为动态入口，StaticKernel客户特定API仍待确认；在线3380004无view权限/revision未知、低BS P99整数离散和完整78点尚待完成。生产0dd000fb未替换。
