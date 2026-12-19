# 自定义 ASC 固定 shape 与 CANN StaticKernel

核对时间：2026-12-18，北京时间约 02:20。官方来源：
https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/920/API/aolapi/docs/zh/ops-lib/appendix/staticKernel_introduction.md

页面版本为 CANN 9.2.X，更新时间 2026/10/19。正文定义：

> 静态Kernel编译是指在编译时指定算子shape大小，运行时不需要指定shape大小。

正文列出 Ascend 950PR&950DT 系列受支持，并说明每个确定 shape 编译一个二进制；其工具流程是 API/profiler Dump 算子 JSON → op_compiler → 安装 .run → 重跑模型。静态 shape 能让编译期完成标量计算，并减少编译器为未知大小插入的同步。

## 本仓库实际证据

`int4_static_source.static_sources` 对 `(H,I,local,BS)` 四元组分别编译，并把所有测量内核的 shape 参数从 device 函数及其调用中删除，在函数体内生成 constexpr。Wire 的 slots/width/local 固定为编译期值，rank、路由 ends 和累计 peer epoch 保持运行数据。各 C ABI 入口拒绝 shape 不匹配的调用，避免在不匹配二进制上执行。

R5B 的四 shape 编译输出、生成源码及 hashes 由检查点/性能 collector 保存；30 项相关 CPU 合同包括七项固定 shape 检查。两 case BS1→448→1、96 个逐 rank Golden 样本和 ACLGraph 通过。测量路径直接 launch 自定义 ASC 二进制，没有通过 aclop/op_type 调用已注册算子库。

据此，当前内核实现了官方定义的“编译时已知 shape、device 运行时不传 shape”的结构条件。不能把这项静态结构确认、CPU 检查或 Golden 当成完整性能验收。

## 工具流程适用范围与保留项

已安装的 `/usr/local/Ascend/cann-9.2.T101/bin/op_compiler` 在独立目录补齐工具依赖后可执行 --help；没有改变 benchmark 的 Python 环境。实际实现读取 API dump 的 op_type/inputs/outputs 并调用 opc，它的 CLI 不接受 `.asc` 或已有直接 launch `.so`。当前没有为 Liquid 算子注册 op_type，也没有生成或安装该工具的 static_kernel .run 包。

因此本次不能声称“执行了 op_compiler 安装流程”。可以确认固定 shape 自定义 ASC 结构，至于客户范式是否要求该特定安装流程而非静态形态，上传快照没有进一步定义，在线文档仍返回3380004。验收表分别记录静态结构证据和工具流程未执行的限制，不隐去此项。

参考：`op-compiler-complete-help.log`、`op-compiler-interface-audit.log`、`op-compiler-executable.log`；`experiments/megamoe/python/deep_ep_experimental/megamoe/int4_static_source.py`；R5B `validation/generated` 和 `binaries.json`。
