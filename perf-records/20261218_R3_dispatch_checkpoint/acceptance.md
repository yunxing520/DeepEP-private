# R3 首版逐项验收

**未按范式验收。** 使用上传快照 04c7ed9866729a315335dd726a0076fe619cf3fc5325dd88111e63817aa8ef67，读取于 2026-12-18 01:05:49 +08:00。线上 revision 未取得，访问错误 3380004。

|要求|实际结果|证据|结论|
|---|---|---|---|
|同 stream 冷 L2、只回装输入、64 KiB ICache、A5、算子 ACLGraph|新候选的双向 profile 正在运行|validation/run-r3-acceptance.sh|待验收|
|SuperKernel 关闭|沿用独立 task 捕获，无多次 MoE 聚合|bench_fragment_acceptance.py|待实际 task 复核|
|StaticKernel 开启|四套完整固定 shape 自定义二进制，官方工具流程仍待核验|validation/generated、binaries.json|固定形状通过；范式项待验收|
|均衡/P99，两快速点，舍弃前三 replay|计划 BS1/448、两类负载、ABBA/BAAB、8 replay|validation/run-r3-acceptance.sh|待验收|
|整数输出、图重放与窗口复用|两 case 16 rank Golden BS1/448/1，mask/预量化/图变化通过|accuracy、validation/run-r3-golden.log|正确性通过|
|dispatch 与实际权重展开有交集|候选已具备独立依赖，trace 尚未采集|liquid_dispatch_fragment.hpp|待验证，不声称已观测重叠|
|看板78点|尚未扫描|manifest.pending|待验收|
|代码、说明、原始输出一同备份|保存候选、编译、Golden、生成源码与所有 CPU 红绿输出|本目录|阶段备份，性能数据待补|
