# R5B：保留硬件事件，修复双 AIV 半 K128 启动超时

CANN 9.2 的 `TPipe::FetchEventID` 只查找空闲位，不写占用位。首版两个 bank 因而取得同一 ID，随后 Projector TQue 还能分配该 ID。用 `AllocEventID<HardEvent>()` 为四类双 bank 事件保留占用位，Gather 的 MTE2_MTE3 事件也实际保留；完成 drain 后释放。保持反量化、K128、fragment、SHMEM 和量化精度的算法不变。新增事件分配红绿合同，原始 CANN 实现摘录保留。此次编译先因两处 dependent template 缺关键字失败，补齐后重新编译和执行；失败日志完整保留。

30 项相关 CPU 回归通过，四 shape 主工作树 bisheng 编译通过。case3 和 case4 均完成 BS=1→448→1，96 个逐 rank 样本的 mismatches/max_abs 均为零、输出 hash 等于参考，ACLGraph 同样通过。首版全 rank 507014 超时在本次复跑消除；事件占用缺陷有明确证据，不能由此推断所有等待气泡均已消除。

本检查点尚未归档性能数据：同 stream L2 刷新/仅回装激活、64 KiB NOP、A5 拉齐、ACLGraph，SuperKernel 关闭、固定 shape 二进制，ABBA/BAAB、8 replay、两 case/两负载/两 BS 正在执行。**未按范式验收。** 待性能完成再保留原始逐 rank/replay、真实算子 span、汇总和逐项结论。R5B 修复代码和本检查点同次提交。

可读上传快照 SHA-256：04c7ed9866729a315335dd726a0076fe619cf3fc5325dd88111e63817aa8ef67。02:15 北京时间在线再次返回 3380004，revision 未知；不声称与在线版本一致。官方 op_compiler 消费单算子 API dump 并由 opc 打包，其与直接 launch 固定 shape 自定义 ASC 内核的关系、BS1 P99 离散、78 点扫描仍待完成。前一版本首次失败可由 26e1fd32 和 2b50e70c 复核。
