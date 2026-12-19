# R5双AIV半K128：首次NPU失败

候选源代码已在26e1fd32提交，29项CPU回归、实际C++游标50,787任务和隔离/主工作树各四shape编译通过。NPU主工作树首次case4 BS1 Golden在第一轮直接launch的`y.cpu()`同步处超时，16rank均报告507014（AICore execution timeout），没有Golden通过或精度输出，也没有进入ACLGraph replay或冷缓存ABBA。原始完整编译/启动日志和逐rank失败记录保留。

**未按范式验收。** 无本轮性能数字，根因尚未确认；不能把CPU序列通过或静态编译通过等同于无事件死锁。下一步读取device/plog确定等待点，重点核对双producer事件、同TPipe手工事件与TQue，以及cooperative提交的依赖闭环。修复后的尝试单独记录，失败版本可由26e1fd32复现。当前R5开关默认关闭，旧R3/R4保留。

官方op_compiler原已安装，在独立临时目录补齐decorator/scipy/attrs/absl/tqdm后--help恢复，未改变NPU benchmark环境；该工具消费单算子API Dump的op_type/inputs/outputs并调用opc打包，自定义ASC直接launch的适用关系继续核对。该附加证据不构成本轮StaticKernel验收。

快照SHA256 04c7ed9866729a315335dd726a0076fe619cf3fc5325dd88111e63817aa8ef67；在线最近3380004无权限，revision未知。待完成：根因/修复、两case Golden1/448/1、按范式原始逐rank/replay、真实算子span、BS1 P99整数偏差和78点扫描。
