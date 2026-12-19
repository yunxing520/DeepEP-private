# 待验证假设：按真实 slot 分布选择本 rank MIX 调度

不是已实现候选，没有编译、Golden或性能结果。只有在R20/R21独立冷缓存对照完成后决定是否实现。

R18 cached17/11相对同场串行的P99八快速点改善6.26%～9.11%，均衡仍有回退；这不能直接说明合并选择器有收益。R19取消独立AIV1 phase后明显回退，R20/R21各自还在测，不能混合它们的跨轮P50。

可在同一MIX调用中用已冻结的本rank cumulative expert ends计算total和max slot count：total>0且5*max>=2*total时选择独立phase，否则选择原28-worker serial batch4。这是一般偏斜检测，不能读取bench load标签，也不能在host同步拷回metadata；各物理worker读取相同稳定ends，空rank走serial。使用整数64位比较避免乘法溢出，不使用历史replay缓存。threshold只是待测参数，不能因为P99生成器已知而宣称通用分布收益。

必须实际保留两调度的原column/K/L1 producer序列。动态phase workers与activation writers会影响task owner和flag消费者，需对plain28/28和split17/11或19/9、独立projector分组分别运行实际C++ oracle。正确性覆盖empty、阈值两侧、1→57344→1和同图换路由；所有rank允许独立选择但SHMEM发送顺序和输出合同不改。不能仅按CPU metadata预测branch，需要原始NPUbranch观测或可审计实际选中task。

可能成本：每调用每lane读取24/40个ends、动态分支、两版本code增加ICache和UB压力；低BS可能吞掉已有收益。优先考虑把分支局限于调度，复用原整行VF/quant、flags allocation/reset、AIV0 K256 producer，不重复分配两个Projector的UB。先RED再实现，所有原始失败与回退同提交。Golden后按同stream冷准备快照、balanced/P99、ABBA/BAAB，候选分别对serial和已测固定split同场比较；不跨轮混算。总体仍未按范式验收，在线revision/客户StaticKernel API/P99整数/full78待完成。
