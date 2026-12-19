# 专项状态验收记录

**未按范式验收。** 标准读取时间2026-12-18T10:50:01.396946+08:00，上传快照SHA-256 04c7ed9866729a315335dd726a0076fe619cf3fc5325dd88111e63817aa8ef67；在线revision=None，读取错误=3380004。

|要求|实际|证据|结论|
|---|---|---|---|
|版本|在线正文未取得；上传快照SHA一致|validation/standard-online*与原件|在线一致性待验收|
|同stream L2/激活回装/64KiB NOP/A5/算子|各已归档NPU记录逐项审计；本记录不新增测量|summary/experiment-inventory及原始record|本记录只做证据汇总|
|A5严格保护|原ClockAlign读取与扫描finalizer交叉复核，迟到负例被拒绝|validation/*raw-clock*与原始时间戳|已归档组独立审计|
|SK关闭/StaticKernel开启|SK环境与完整shape binary/header身份由每轮审计|各record environment/generated/binaries|客户特定StaticKernel API解释待验收|
|均衡/P99、BS1/448、丢前三|逐pair同场原始rank/replay，无跨轮混算|summary/stage-pairs|已测点结果，不声明整体收益|
|P99三项线上参考比例|原始整数路由和离散偏差保留|各record route-profile-audit|低BS偏差待验收|
|全78点扩展扫描（用户补充为可选）|96/624 point/order|summary/scan78-r11与validation-scope.md|覆盖状态保留，不作为后续每轮门槛|
|代码/数据/说明/失败同次Git|本记录复制审计代码，原始数据按不可变commit索引|summary/experiment-inventory|摘要不代替原始记录|
