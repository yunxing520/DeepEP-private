# R23 可选：稳定ends下的热点首slot快速判定

状态：仅计划与归档输入读数分析，没有实现、编译或NPU性能。先取得R22实际分支证据与串行同场测量，再决定是否开始；剩余不足75分钟不开始新实现。

09:40决策：R22串行同场16/16点、8192rank/replay与准备、320A5、96Golden完整，16ba214f已推送/bundle/clean同步。BS448 P99四点改善3.54%～5.16%，BS1 P99回退0.80%～1.92%，均衡回退5.47%～16.62%，不作为默认。当前剩余约80分钟，满足启动门槛，开始隔离R23。优先只与冻结R22完整扫描自适应调度同场对照，两arm均保持adaptive/plain28/cached17-11，B仅启用首slot shortcut；额外baseline-route-adaptive参数显式选择原R22控制，正常默认仍不变。先保存RED/GREEN，再隔离编译、Golden/实际MIX换路由诊断、16点冷准备pair；不把P99改善推广到均衡，不把两次读取当作收益。若时间无法保证完整pair和最终备份，保留失败或未完成证据，优先完成已编译R11批次。准备余量两arm均1500000us，原raw A5 guard保持。

动机：R22每个MIX worker完整读取24/40个稳定ends。R18实际16点、256rank归档路由中，128个P99 rank的最热slot均位于0且达到40%，另外128个balanced rank都未达阈值。这支持评估一个普遍有效的首slot检查，不把特定构造或读取次数当作NPU收益。正常控制保持原完整扫描及所有binary身份。

候选在明确已通过integer-buffer合同、内部构建的稳定单调ends下读取last总数与first行数；first非负、不超过total且5*first>=2*total时直接split，否则退回原完整UseSplit。全部数学/调度/flags/SHMEM/source默认不变。不读取load标签，不缓存历史路由。对未知或非单调ends不扩展接口合同，严格原扫描仍可显式选择；原接口并未支持将任意非法ends送入分组算子。

RED：实际C++执行完整/快速predicate，在多种随机有效分布、热点位置变动、空输入、40%阈值两侧、64位、1→57344→1及同一ends数组换路由逐点等价；GM stub记录首热点2次读取、非首热点退回原扫描，证明fallback无遗漏。动态/四完整shape/env/CLI/report、无效组合前置拒绝。Matmul、Projector单UB、原初始化清零join/drain保持byte-identical。独立MIX trace使用同一predicate，正常性能入口不写诊断。

GREEN后隔离编译候选与R22完整扫描控制，generated headers/flags/binary SHA核对默认控制；仅NPU空闲时编译。独立Golden及实际MIX换路由诊断；先与R22完整扫描同场快速16点对照，必要时serial独立pair。继续显式1.5秒host准备余量但原A5 guard不变，raw所有迟到组拒绝。ICache或balanced多两次读可能回退，失败也记录。

代码、所有失败/CPU原始读数/NPU逐rank-replay/profiler/标准快照与验收结论同次Git；如只到计划或CPU阶段，以未按范式验收保留，不声称优化收益。优先完成现有R22测量，随后R11已编译full78扩充覆盖。
